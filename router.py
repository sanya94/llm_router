#Imports & Environment Setup
import os
import logging
from dotenv import load_dotenv
import yaml
try:
    import tiktoken
except ImportError:
    tiktoken = None
from langchain_litellm import ChatLiteLLM
from langchain_core.messages import HumanMessage, AIMessage
from typing import Tuple, Any
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLMRouter:
    def __init__(self):
        # Load config.yaml
        try:
            with open("config.yaml", "r") as f:
                config_data = yaml.safe_load(f)
            self.config = config_data["llm_router"]
        except FileNotFoundError:
            raise FileNotFoundError("config.yaml not found.")
        except KeyError:
            raise KeyError("Invalid config.yaml structure.")

        # Load API Keys from .env
        gemini_key = os.getenv("GEMINI_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")
        if not gemini_key or not groq_key:
            raise ValueError("API keys not found in .env.")

        # Initialize Gemini & Groq Models
        self.gemini_llm = ChatLiteLLM(
            model="gemini/gemini-2.5-flash",
            temperature=self.config["providers"]["gemini"]["temperature"],
            max_tokens=self.config["providers"]["gemini"]["max_tokens"],
            api_key=gemini_key
        )
        self.grok_llm = ChatLiteLLM(
            model="groq/llama-3.3-70b-versatile",
            temperature=self.config["providers"]["grok"]["temperature"],
            max_tokens=self.config["providers"]["grok"]["max_tokens"],
            api_key=groq_key
        )

        # Set Logging Level & Init Log Message
        logger.setLevel(self.config["logging"]["level"])
        logger.info("LLMRouter initialized successfully with Gemini 2.5 Flash + Groq Llama 3.3 70B.")
    
    #Token Estimation
    def _estimate_tokens(self, query: str) -> int:
        if tiktoken:
            try:
                enc = tiktoken.get_encoding("cl100k_base")
                return len(enc.encode(query))
            except:
                pass
        return int(len(query.split()) * 1.3)

    #Routing Logic
    def _route(self, query: str) -> dict:
        query_lower = query.lower()
        tokens = self._estimate_tokens(query)
        
        # Default decision structure
        decision = {
            "primary_provider": self.gemini_llm, 
            "provider_name": "Gemini",
            "reason_code": "DEFAULT",
            "reason_details": f"Default fallback. Tokens: {tokens}",
            "tokens": tokens,
            "routing_info": {}
        }

        # Check for coding keywords
        coding_keywords = self.config["rules"]["query_type_keywords"]["coding"]
        for kw in coding_keywords:
            if kw in query_lower:
                decision.update({
                    "primary_provider": self.grok_llm,
                    "provider_name": "Grok",
                    "reason_code": "CODING_KEYWORD",
                    "reason_details": f"Coding keyword '{kw}' detected. Tokens: {tokens}",
                    "routing_info": {"matched_keyword": kw}
                })
                return decision

        # Check for length threshold
        if tokens > self.config["rules"]["token_threshold"]:
            decision.update({
                "primary_provider": self.grok_llm,
                "provider_name": "Grok",
                "reason_code": "TOKEN_THRESHOLD",
                "reason_details": f"Query too long for Gemini ({tokens} > {self.config['rules']['token_threshold']})",
            })
            return decision

        # Check for cost optimization
        if self.config["rules"]["cost_optimization"]["prefer_cheaper_for_short"]:
            gemini_cost = tokens * self.config["rules"]["cost_optimization"]["gemini_cost_per_token"]
            grok_cost = tokens * self.config["rules"]["cost_optimization"]["grok_cost_per_token"]
            
            if gemini_cost < grok_cost:
                decision.update({
                    "primary_provider": self.gemini_llm,
                    "provider_name": "Gemini",
                    "reason_code": "COST_OPTIMIZATION",
                    "reason_details": f"Gemini is cheaper (Est: ${gemini_cost:.6f} vs ${grok_cost:.6f})",
                    "routing_info": {"gemini_cost": gemini_cost, "grok_cost": grok_cost}
                })
                return decision

        return decision

    #Completion Function
    def completion(self, query: str) -> dict:
        """
        Returns a dictionary with comprehensive metadata about the routing and execution process.
        """
        route_decision = self._route(query)
        primary_provider = route_decision["primary_provider"]
        backup_provider = self.gemini_llm if primary_provider == self.grok_llm else self.grok_llm
        
        providers_to_try = [
            (primary_provider, route_decision["provider_name"]),
            (backup_provider, "Gemini" if route_decision["provider_name"] == "Grok" else "Grok")
        ]

        routing_log = []

        for i, (provider, provider_name) in enumerate(providers_to_try):
            attempt_info = {
                "attempt": i + 1,
                "provider": provider_name,
            }
            
            try:

                response_msg = provider.invoke([HumanMessage(content=query)])
                
                logger.info(f"Query success on attempt {i+1} with {provider_name}")
                
                # Check if fallback happened (if i > 0, it means the first provider failed)
                fallback_details = None
                if i > 0:
                    # Get error from the first failed attempt
                    prev_failure = routing_log[0]
                    fallback_details = f"Fallback triggered because {prev_failure['provider']} failed. Error: {prev_failure.get('error', 'Unknown')}"

                return {
                    "content": response_msg.content,
                    "final_provider": provider_name,
                    "total_attempts": i + 1,
                    "initial_choice": route_decision["provider_name"],
                    "reason_details": route_decision["reason_details"],
                    "fallback_warning": fallback_details if i > 0 else "No fallback needed",
                    "routing_log": routing_log 
                }

            except Exception as e:
                # Failure
                attempt_info["status"] = "failed"
                attempt_info["error"] = str(e)
                routing_log.append(attempt_info)
                logger.warning(f"Provider {provider_name} failed: {e}")

        # If we exit the loop, all providers failed
        return {
            "content": f"All providers failed. History: {routing_log}",
            "final_provider": "None",
            "total_attempts": len(providers_to_try),
            "initial_choice": route_decision["provider_name"],
            "reason_details": route_decision["reason_details"],
            "fallback_warning": "All providers failed",
        }
