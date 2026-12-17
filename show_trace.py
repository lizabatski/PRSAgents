import json, sys

t = json.load(open(sys.argv[1]))

for m in t["messages"]:
    if m["role"] == "assistant":
        if m.get("content"):
            print("\nQWEN SAYS:", m["content"])
        for c in m.get("tool_calls", []):
            print("\nTOOL CALL:", c["function"]["name"], json.dumps(c["function"]["arguments"]))
    elif m["role"] == "tool":
        print("RESULT:", m["content"])

print("\nFINAL SELECTION:", t["selected"])
print("Evaluations used:", t["evaluations_used"])
