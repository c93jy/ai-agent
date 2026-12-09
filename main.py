import os
import argparse
import json
import sys
from dotenv import load_dotenv
from openai import OpenAI
from prompts import system_prompt
from call_function import available_functions, call_function


load_dotenv()
api_key = os.environ.get("OPENROUTER_API_KEY")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)

def main():
    parser = argparse.ArgumentParser(description="Chatbot")
    parser.add_argument("user_prompt", type=str, help="User prompt")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    args = parser.parse_args()
    # Now we can access `args.user_prompt`
    prompt = args.user_prompt

    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]

    for _ in range(20):
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=messages,
            tools=available_functions
        )
        if response.usage is None:
            raise RuntimeError(
                "No usage metadata in the response. The API request likely failed."
            )
        if args.verbose:
            print(f"User prompt: {prompt}")
            print(f"Prompt tokens: {response.usage.prompt_tokens}")
            print(f"Response tokens: {response.usage.completion_tokens}")
    #print("Response:")
    #print(response.choices[0].message.content)
    #print("Hello from ai-agent!")
    #print("Key loaded:", api_key is not None)
        message = response.choices[0].message
        messages.append(message)

        if message.tool_calls:
            for tool_call in message.tool_calls:
                result_message = call_function(tool_call, args.verbose)
                if not result_message["content"]:
                    raise RuntimeError(
                        f"Empty result from function {tool_call.function.name}"
                    )
                messages.append(result_message)
                if args.verbose:
                    print(f"-> {result_message['content']}")
            #function_args = json.loads(tool_call.function.arguments or "{}")
            #print(f"Calling function: {tool_call.function.name}({function_args})")
        else:
            print("Response:")
            print(message.content)
            break
    else:
        print("Error: agent did not finish within 20 iterations")
        sys.exit(1)

if __name__ == "__main__":
    main()
