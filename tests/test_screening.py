import unittest
from screening import score_agent, route, redact, normalize_agent, extract_text

class ScreeningTests(unittest.TestCase):
    def test_weighted_score(self):
        self.assertEqual(score_agent({"skills":{"score":100},"experience":{"score":60},"education":{"score":80}}),{"score":84})
    def test_thresholds(self):
        for value,expected in [(75,"shortlist"),(74,"review"),(50,"review"),(49,"not_matched")]:
            self.assertEqual(route({"score":value}),expected)
    def test_redaction(self):
        self.assertNotIn("test@example.com",redact("SQL test@example.com"))
    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            normalize_agent({"score":"nan"})
    def test_text(self):
        self.assertIn("SQL",extract_text("sample.txt",b"Skills: SQL and Python. Project: sales analytics."))
    def test_short_resume(self):
        with self.assertRaises(ValueError):
            extract_text("empty.txt",b"SQL")

if __name__ == "__main__":
    unittest.main()

class GraphTests(unittest.TestCase):
    def test_mocked_full_workflow(self):
        try:
            import langgraph
        except ImportError:
            self.skipTest("LangGraph not installed")
        from screening import build_graph
        def fake(prompt):
            if "Return JSON: {\"items\"" in prompt:
                return {"items":["Verify candidate evidence"]}
            return {"score": 80, "evidence":"SQL project", "gaps":[]}
        result = build_graph(fake).invoke({"jd":"SQL analyst role","resume":"Relevant SQL project with experience."})
        self.assertEqual(result["score"],80)
        self.assertEqual(result["decision"],"Shortlist for review")
        self.assertEqual(result["advice"],["Verify candidate evidence"])
