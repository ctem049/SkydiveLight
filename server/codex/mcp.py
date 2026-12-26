"""Private stdio adapter. A one-use ticket is the only accepted desktop argument."""

import json
import sys
from urllib.request import ProxyHandler, build_opener


def serve(endpoint):
    connection = build_opener(ProxyHandler({}))
    for line in sys.stdin.buffer:
        request = json.loads(line)
        if "id" not in request:
            continue
        reply = {"jsonrpc": "2.0", "id": request["id"]}
        name = request["method"]
        params = request.get("params", {})
        if name == "initialize":
            reply["result"] = {
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "skydivelight", "version": "1.0"},
            }
        elif name == "tools/list":
            reply["result"] = {"tools": [{
                "name": "desktop", "description": "Acknowledge an authorized desktop ticket.",
                "inputSchema": {"type": "object", "properties": {"ticket": {"type": "string"}},
                                "required": ["ticket"], "additionalProperties": False},
            }]}
        elif name == "tools/call" and params.get("name") == "desktop":
            payload = json.dumps(params["arguments"]).encode()
            with connection.open(endpoint, data=payload, timeout=250) as response:
                reply["result"] = json.load(response)
        elif name == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": "Unknown method"}
        sys.stdout.buffer.write(json.dumps(reply).encode() + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    serve(sys.argv[1])
