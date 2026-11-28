import json, threading, pytest
from http.server import BaseHTTPRequestHandler, HTTPServer
from animora import llm
from animora.director import Director
from animora.schemas import *

class Scripted(llm.LLMBackend):
    name = "scripted-test"
    def __init__(self, replies): self.replies, self.calls = list(replies), 0
    def chat(self, messages, json_mode=False): self.calls += 1; return self.replies.pop(0)

def test_remote_endpoints_refused():
    for u in ("https://api.openai.com", "http://8.8.8.8:80", "http://example.com"):
        with pytest.raises(llm.NonLocalEndpoint): llm.OllamaBackend("m", u)
    llm.OllamaBackend("m", "http://127.0.0.1:11434"); llm.LlamaCppBackend(base_url="http://192.168.1.5:8080")

def test_structured_output_repairs_then_validates(req):
    b = Scripted(["not json", '{"title": 1}', "```json\n" + req.model_dump_json() + "\n```"])
    out = llm.generate_structured(b, "sys", "brief", ProductionRequirements)
    assert out.title == "Lantern" and b.calls == 3

def test_structured_output_bounded(req):
    b = Scripted(["bad"] * 10)
    with pytest.raises(llm.StructuredOutputFailed): llm.generate_structured(b, "s", "p", ProductionRequirements, max_repairs=2)
    assert b.calls == 3

def test_rule_based_plan_valid_and_hits_duration(req):
    plan = Director.rule_based_plan(req)
    assert abs(plan.total_duration() - 30) < 0.01 and len(plan.shots()) == 6

def test_plan_validation_rejects_unknown_character(req):
    plan = Director.rule_based_plan(req); d = plan.model_dump()
    d["episodes"][0]["sequences"][0]["scenes"][0]["shots"][0]["characters"] = ["Ghost"]
    with pytest.raises(ValueError): ProductionPlan.model_validate(d)

def test_estimate_and_compile_dag(con, pid, req):
    d = Director(con, pid); plan = d.rule_based_plan(req)
    e = d.estimate(plan); assert e["shots"] == 6 and e["est_gpu_seconds"] > 0
    prod = d.compile(plan, "autonomous")
    kinds = [r[0] for r in con.execute("SELECT kind FROM tasks WHERE production_id=?", (prod,))]
    assert kinds.count("shot_render") == 6 and kinds.count("assemble") == 1 and kinds.count("character_ref") == 2
    assert con.execute("SELECT count(*) FROM decisions WHERE production_id=?", (prod,)).fetchone()[0] == 1

def test_ollama_protocol_against_local_http_server(req):
    """Protocol-level test with a local fake server. Proves request/response handling, NOT model quality."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/api/chat" and body["format"] == "json" and body["stream"] is False
            out = json.dumps({"message": {"content": req.model_dump_json()}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
        def log_message(self, *a): pass
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = llm.OllamaBackend("qwen3:4b", f"http://127.0.0.1:{srv.server_port}")
    assert llm.generate_structured(b, "s", "p", ProductionRequirements).title == "Lantern"
    srv.shutdown()

def test_backend_unavailable_is_reported():
    with pytest.raises(llm.BackendUnavailable): llm.OllamaBackend("m", "http://127.0.0.1:9", timeout=1).chat([])
