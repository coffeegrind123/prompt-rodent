"""Unit tests for prompt-rodent's own code (rodent/, eval/, and the marked
changes in psq_rag/). No network, GPU or downloaded assets needed:

  python -m unittest discover -s tests -t . -v
"""
import io
import json
import os
import pickle
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

import numpy as np

from rodent import assets, llm, server
from rodent.exact_index import ExactCosineIndex


class ExactIndexTest(unittest.TestCase):
    def test_matches_brute_force_order_and_distance(self):
        rng = np.random.default_rng(0)
        rows = rng.normal(size=(200, 16)).astype(np.float32)
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        q = rng.normal(size=16).astype(np.float32)

        labels, dists = ExactCosineIndex(rows).knn_query(q, k=5)

        sims = rows @ (q / np.linalg.norm(q))
        expected = np.argsort(-sims)[:5]
        self.assertEqual(labels.shape, (1, 5))
        self.assertEqual(list(labels[0]), list(expected))
        np.testing.assert_allclose(dists[0], 1.0 - sims[expected], rtol=1e-5)

    def test_k_larger_than_rows(self):
        rows = np.eye(3, dtype=np.float32)
        labels, _ = ExactCosineIndex(rows).knn_query(np.array([1, 0, 0], dtype=np.float32), k=10)
        self.assertEqual(labels.shape, (1, 3))
        self.assertEqual(int(labels[0][0]), 0)


class Evil:
    """Unpickling this would call os.system."""

    def __reduce__(self):
        return (os.system, ("echo pwned",))


class PickleGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets.install_pickle_guards()

    def test_joblib_refuses_a_global_off_the_list(self):
        import joblib

        buf = io.BytesIO()
        pickle.dump(Evil(), buf)
        buf.seek(0)
        with self.assertRaises(assets.UnsafePickle):
            joblib.load(buf)

    def test_joblib_loads_allowed_numpy(self):
        import joblib

        buf = io.BytesIO()
        joblib.dump(np.arange(4, dtype=np.float32), buf)
        buf.seek(0)
        np.testing.assert_array_equal(joblib.load(buf), np.arange(4, dtype=np.float32))

    def test_gensim_unpickle_refuses_a_global_off_the_list(self):
        import tempfile

        import gensim.utils

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            pickle.dump(Evil(), f)
        try:
            with self.assertRaises(assets.UnsafePickle):
                gensim.utils.unpickle(f.name)
        finally:
            os.unlink(f.name)


class LlmTest(unittest.TestCase):
    PROXY = {"RODENT_DEEPSEEK_PROXY": "http://u-country-{country}-session-{session}:p%3Aw@proxy.example:10000",
             "RODENT_DEEPSEEK_PROXY_COUNTRIES": "fi"}

    def test_no_key_raises(self):
        llm.begin_request("")
        with self.assertRaises(llm.LlmUnavailable) as ctx:
            llm.chat_model(temperature=0, max_tokens=10)
        self.assertEqual(ctx.exception.code, "DEEPSEEK_NO_KEY")

    def test_direct_without_a_proxy(self):
        with mock.patch.dict(os.environ, {"RODENT_DEEPSEEK_PROXY": "", "RODENT_DEEPSEEK_REQUIRE_PROXY": ""}):
            self.assertIsNone(llm.proxy_url())
            self.assertTrue(llm.can_call())

    def test_required_proxy_missing_raises(self):
        llm.begin_request("sk-test")
        with mock.patch.dict(os.environ, {"RODENT_DEEPSEEK_PROXY": "", "RODENT_DEEPSEEK_REQUIRE_PROXY": "1"}):
            self.assertFalse(llm.can_call())
            with self.assertRaises(llm.LlmUnavailable) as ctx:
                llm.chat_model(temperature=0, max_tokens=10)
        self.assertEqual(ctx.exception.code, "DEEPSEEK_PROXY_UNCONFIGURED")

    def test_proxy_template_fills_session_and_country(self):
        with mock.patch.dict(os.environ, self.PROXY):
            url = llm.proxy_url()
            self.assertNotEqual(url, llm.proxy_url())
        self.assertTrue(url.startswith("http://u-country-FI-session-"))
        self.assertTrue(url.endswith(":p%3Aw@proxy.example:10000"))
        self.assertNotIn("{", url)

    def test_model_uses_deepseek_with_the_request_key(self):
        state = llm.begin_request("sk-secret")
        with mock.patch.dict(os.environ, self.PROXY):
            model = llm.chat_model(temperature=0.1, max_tokens=99)
        chat = model.first
        self.assertEqual(chat.openai_api_base, llm.DEEPSEEK_BASE_URL)
        self.assertEqual(chat.openai_api_key.get_secret_value(), "sk-secret")
        self.assertEqual(state.calls, 1)

    def test_think_blocks_are_dropped_before_parsing(self):
        # A <think> block in the answer made the stage's JSON parser reject the
        # whole reply, so the stage silently returned nothing.
        from langchain_core.messages import AIMessage
        from langchain_core.output_parsers import PydanticOutputParser
        from pydantic import BaseModel

        class Reply(BaseModel):
            tags: list

        llm.begin_request("k")
        with mock.patch.dict(os.environ, self.PROXY):
            model = llm.chat_model(temperature=0, max_tokens=10)
        parser = PydanticOutputParser(pydantic_object=Reply)
        for content in ('<think>\n\n</think>\n{"tags": ["solo"]}', '<THINK>{"tags": ["x"]}</THINK>{"tags": ["solo"]}',
                        '</think>{"tags": ["solo"]}', '{"tags": ["solo"]}'):
            with self.subTest(content=content[:20]):
                with mock.patch.object(type(model.first), "invoke", return_value=AIMessage(content=content)):
                    self.assertEqual(parser.invoke(model.invoke("x")).tags, ["solo"])


class ServerTest(unittest.TestCase):
    """The HTTP layer, with the pipeline replaced."""

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        server._ready.set()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, body, key="sk-test"):
        data = json.dumps(body).encode() if not isinstance(body, bytes) else body
        req = urllib.request.Request(f"{self.url}/tags", data=data, method="POST",
                                     headers={"Content-Type": "application/json", **({"X-DeepSeek-Key": key} if key else {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def fake_run(self, statuses, tags=("solo",), seen=None):
        def run(text, use_llm=True, more_explicit=False):
            if seen is not None:
                seen.append(more_explicit)
            state = llm._current.get()
            state.statuses.extend(statuses)
            state.calls += len(statuses)
            return {"tags": list(tags), "stages": {}, "timings": {"total": 0.1}, "log": ["x"]}
        return run

    def with_proxy(self):
        return mock.patch.dict(os.environ, LlmTest.PROXY)

    def test_ok(self):
        with self.with_proxy(), mock.patch.object(server.pipeline, "run", self.fake_run([200, 200])):
            status, body = self.post({"text": "a fox"})
        self.assertEqual(status, 200)
        self.assertEqual(body["tags"], ["solo"])
        self.assertEqual(body["llm"]["calls"], 2)
        self.assertNotIn("log", body)

    def test_no_key_is_401_without_running(self):
        with self.with_proxy(), mock.patch.object(server.pipeline, "run") as run:
            status, body = self.post({"text": "a fox"}, key="")
        self.assertEqual((status, body["code"]), (401, "DEEPSEEK_NO_KEY"))
        run.assert_not_called()

    def test_server_default_key_is_used_without_a_header(self):
        with self.with_proxy(), mock.patch.dict(os.environ, {"RODENT_DEEPSEEK_KEY": "sk-server"}), \
                mock.patch.object(server.pipeline, "run", self.fake_run([200])):
            status, body = self.post({"text": "a fox"}, key="")
        self.assertEqual(status, 200)

    def test_more_explicit_reaches_the_pipeline_only_when_true(self):
        seen = []
        with self.with_proxy(), mock.patch.object(server.pipeline, "run", self.fake_run([200], seen=seen)):
            self.post({"text": "a fox", "more_explicit": True})
            self.post({"text": "a fox", "more_explicit": "yes"})
            self.post({"text": "a fox"})
        self.assertEqual(seen, [True, False, False])

    def test_required_proxy_missing_is_503(self):
        with mock.patch.dict(os.environ, {"RODENT_DEEPSEEK_PROXY": "", "RODENT_DEEPSEEK_REQUIRE_PROXY": "1"}), \
                mock.patch.object(server.pipeline, "run") as run:
            status, body = self.post({"text": "a fox"})
        self.assertEqual((status, body["code"]), (503, "DEEPSEEK_PROXY_UNCONFIGURED"))
        run.assert_not_called()

    def test_rejected_key_is_401(self):
        with self.with_proxy(), mock.patch.object(server.pipeline, "run", self.fake_run([401, 401])):
            status, body = self.post({"text": "a fox"})
        self.assertEqual((status, body["code"]), (401, "DEEPSEEK_BAD_KEY"))

    def test_no_balance_is_402(self):
        with self.with_proxy(), mock.patch.object(server.pipeline, "run", self.fake_run([402])):
            status, body = self.post({"text": "a fox"})
        self.assertEqual((status, body["code"]), (402, "DEEPSEEK_NO_BALANCE"))

    def test_every_call_failed_is_502(self):
        with self.with_proxy(), mock.patch.object(server.pipeline, "run", self.fake_run([500, 503])):
            status, body = self.post({"text": "a fox"})
        self.assertEqual((status, body["code"]), (502, "DEEPSEEK_HTTP"))

    def test_bad_bodies_are_400(self):
        for body in ({"text": ""}, {"text": 5}, {"nope": 1}, b"not json", {"text": "x" * (server.MAX_TEXT + 1)}):
            with self.subTest(body=str(body)[:30]):
                status, _ = self.post(body)
                self.assertEqual(status, 400)

    def test_not_ready_is_503(self):
        server._ready.clear()
        try:
            status, body = self.post({"text": "a fox"})
        finally:
            server._ready.set()
        self.assertEqual((status, body["code"]), (503, "RODENT_LOADING"))


class ServiceTest(unittest.TestCase):
    """rodent/service.py, which the HTTP service and the Space share."""

    def test_key_is_logged_masked_only(self):
        from rodent import service

        def run(text, use_llm=True, more_explicit=False):
            llm._current.get().statuses.append(200)
            llm._current.get().calls += 1
            return {"tags": ["solo"], "stages": {}, "timings": {"total": 0.1}}

        key = "sk-0123456789abcdefSECRET"
        with mock.patch.dict(os.environ, {"RODENT_DEEPSEEK_REQUIRE_PROXY": ""}), \
                mock.patch.object(service.pipeline, "run", run), self.assertLogs("rodent", "INFO") as logs:
            status, out = service.tag("a fox", key=key)
        self.assertEqual(status, 200)
        self.assertNotIn(key, "\n".join(logs.output))
        self.assertNotIn(key, json.dumps(out))
        self.assertIn(service.mask(key), "\n".join(logs.output))

    def test_bad_text_is_400_with_a_code(self):
        from rodent import service

        for text in ("", "   ", None, 5, "x" * (service.MAX_TEXT + 1)):
            with self.subTest(text=str(text)[:20]):
                self.assertEqual(service.tag(text, key="k")[0], 400)


class PipelineRulesTest(unittest.TestCase):
    def test_solo_anthro_feral_keeps_higher_score(self):
        from rodent import pipeline

        logs = []
        tags = ["solo", "anthro", "feral", "wolf"]
        self.assertEqual(pipeline._resolve_solo_body(tags, {"anthro": 0.2, "feral": 0.7}, logs.append),
                         ["solo", "feral", "wolf"])
        self.assertEqual(pipeline._resolve_solo_body(tags, {}, logs.append), ["solo", "anthro", "wolf"])
        self.assertEqual(len(logs), 2)

    def test_anthro_feral_kept_without_solo(self):
        from rodent import pipeline

        tags = ["duo", "anthro", "feral"]
        self.assertEqual(pipeline._resolve_solo_body(tags, {"anthro": 0.9}, lambda _m: None), tags)


class CoocTest(unittest.TestCase):
    def test_followers_of_offered_anchors(self):
        import tempfile
        from rodent import pipeline

        table = {"table": {"anal_penetration": [["anus", 0.9], ["penis", 0.8], ["rare_tag", 0.95]],
                           "sex": [["penis", 0.85], ["nude", 0.7]]}}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(table, f)
        pipeline._cooc_table.cache_clear()
        allowed = lambda t: t != "rare_tag"
        with mock.patch.object(pipeline, "COOC_PATH", f.name), \
                mock.patch.object(pipeline, "_classifier_allowed", allowed), \
                mock.patch.object(pipeline, "COOC_MAX_ADDED", 2):
            got = pipeline.cooc_followers(["anal_penetration", "sex", "fox"], {"anus"})
        pipeline._cooc_table.cache_clear()
        os.unlink(f.name)
        # anus already offered, rare_tag not allowed; penis takes its best p; capped at 2.
        self.assertEqual(got, [("penis", 0.85), ("nude", 0.7)])

    def test_off_without_a_table(self):
        from rodent import pipeline

        pipeline._cooc_table.cache_clear()
        with mock.patch.object(pipeline, "COOC_PATH", ""):
            self.assertEqual(pipeline.cooc_followers(["sex"], set()), [])
        pipeline._cooc_table.cache_clear()


class ClassifierCandidatesTest(unittest.TestCase):
    RANKED = [("mammal", 0.9), ("anthro", 0.8), ("clothing", 0.5), ("penis", 0.4), ("smile", 0.3),
              ("anus", 0.05), ("sex", 0.01)]

    def run_with(self, **env):
        from rodent import pipeline

        patches = [mock.patch.object(pipeline, "_classifier", lambda: {"thresholds": {"mammal": 0.85}}),
                   mock.patch.object(pipeline, "classifier_scores", lambda texts: [self.RANKED]),
                   mock.patch.object(pipeline, "_classifier_allowed", lambda t: True),
                   mock.patch.object(pipeline, "nsfw_tags", lambda: {"penis", "anus", "sex"})]
        patches += [mock.patch.object(pipeline, k, v) for k, v in env.items()]
        for p in patches:
            p.start()
        try:
            return pipeline.run_classifier("x")
        finally:
            for p in patches:
                p.stop()

    def test_top_k_only_by_default(self):
        out = self.run_with(CLASSIFIER_CANDIDATE_TOP_K=2, CLASSIFIER_EXTRA_NSFW_K=0, CLASSIFIER_CANDIDATE_MIN_PROB=0)
        self.assertEqual(out["auto_tags"], ["mammal"])
        self.assertEqual(out["candidate_tags"], ["anthro", "clothing"])

    def test_extra_slots_take_nsfw_tags_above_the_floor(self):
        out = self.run_with(CLASSIFIER_CANDIDATE_TOP_K=2, CLASSIFIER_EXTRA_NSFW_K=5,
                            CLASSIFIER_EXTRA_NSFW_MIN_PROB=0.02, CLASSIFIER_CANDIDATE_MIN_PROB=0)
        # smile is not NSFW; sex is below the floor.
        self.assertEqual(out["candidate_tags"], ["anthro", "clothing", "penis", "anus"])

    def test_request_override_adds_extra_nsfw_candidates(self):
        from rodent import pipeline

        out = self.run_with(CLASSIFIER_CANDIDATE_TOP_K=2, CLASSIFIER_EXTRA_NSFW_K=0,
                            CLASSIFIER_EXTRA_NSFW_MIN_PROB=0.02, CLASSIFIER_CANDIDATE_MIN_PROB=0)
        self.assertEqual(out["candidate_tags"], ["anthro", "clothing"])
        with mock.patch.object(pipeline, "_classifier", lambda: {"thresholds": {"mammal": 0.85}}), \
                mock.patch.object(pipeline, "classifier_scores", lambda texts: [self.RANKED]), \
                mock.patch.object(pipeline, "_classifier_allowed", lambda t: True), \
                mock.patch.object(pipeline, "nsfw_tags", lambda: {"penis", "anus", "sex"}), \
                mock.patch.object(pipeline, "CLASSIFIER_CANDIDATE_TOP_K", 2), \
                mock.patch.object(pipeline, "CLASSIFIER_EXTRA_NSFW_K", 0), \
                mock.patch.object(pipeline, "CLASSIFIER_CANDIDATE_MIN_PROB", 0):
            out = pipeline.run_classifier("x", extra_nsfw_k=pipeline.MORE_EXPLICIT_NSFW_K)
        self.assertEqual(out["candidate_tags"], ["anthro", "clothing", "penis", "anus"])

    def test_min_prob_widens_past_top_k(self):
        out = self.run_with(CLASSIFIER_CANDIDATE_TOP_K=1, CLASSIFIER_EXTRA_NSFW_K=0, CLASSIFIER_CANDIDATE_MIN_PROB=0.3)
        self.assertEqual(out["candidate_tags"], ["anthro", "clothing", "penis", "smile"])


class ThresholdTest(unittest.TestCase):
    def test_nsfw_tags_use_their_own_target(self):
        import tempfile
        from pathlib import Path
        from rodent import pipeline

        rows = ["tag,target_precision,threshold", "mammal,0.95,0.3", "mammal,0.9,0.1",
                "nude,0.95,0.6", "nude,0.9,0.4"]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "classifier_precision_thresholds_calibrated.csv").write_text("\n".join(rows) + "\n")
            with mock.patch.object(pipeline, "nsfw_tags", lambda: {"nude"}), \
                    mock.patch.object(pipeline, "CLASSIFIER_AUTO_PRECISION", 0.95), \
                    mock.patch.object(pipeline, "CLASSIFIER_AUTO_PRECISION_NSFW", 0.9):
                self.assertEqual(pipeline.load_thresholds(Path(d)), {"mammal": 0.3, "nude": 0.4})
            with mock.patch.object(pipeline, "nsfw_tags", lambda: {"nude"}), \
                    mock.patch.object(pipeline, "CLASSIFIER_AUTO_PRECISION", 0.95), \
                    mock.patch.object(pipeline, "CLASSIFIER_AUTO_PRECISION_NSFW", 0.95):
                self.assertEqual(pipeline.load_thresholds(Path(d)), {"mammal": 0.3, "nude": 0.6})


class SelectionVariantTest(unittest.TestCase):
    def test_auto_follows_the_classifier(self):
        from rodent import pipeline

        with mock.patch.object(pipeline, "SELECT_PROMPT_MODE", "auto"), \
                mock.patch.object(pipeline, "nsfw_tags", lambda: {"penis", "nude"}):
            self.assertEqual(pipeline.selection_variant(["mammal", "penis"]), "implied")
            self.assertEqual(pipeline.selection_variant(["mammal", "fox"]), "explicit")
        with mock.patch.object(pipeline, "SELECT_PROMPT_MODE", "implied"):
            self.assertEqual(pipeline.selection_variant(["fox"]), "implied")

    def test_override_picks_the_template_for_one_request(self):
        from psq_rag.llm import select

        token = select.SELECT_VARIANT_OVERRIDE.set("explicit")
        try:
            self.assertIs(select._get_select_system_template(), select.SELECT_SYSTEM_TEMPLATE)
        finally:
            select.SELECT_VARIANT_OVERRIDE.reset(token)
        os.environ.pop("PSQ_SELECT_PROMPT_VARIANT", None)
        self.assertIs(select._get_select_system_template(), select.SELECT_SYSTEM_TEMPLATE_IMPLIED)


class ProposeTest(unittest.TestCase):
    def test_parse_proposal(self):
        from psq_rag.llm.propose import parse_proposal

        self.assertEqual(parse_proposal('{"tags": ["Anal Penetration", "fox", "fox", 3, " cum_inside "]}'),
                         ["anal_penetration", "fox", "cum_inside"])
        self.assertEqual(parse_proposal("not json"), [])
        self.assertEqual(parse_proposal('["fox"]'), [])

    def test_resolve_proposals(self):
        from rodent import pipeline

        aliases = {"vulva": ["pussy"], "fox": ["fox"]}
        allowed = lambda t: t not in {"artist_x", "made_up"}
        with mock.patch.object(pipeline, "get_alias2tags", lambda: aliases), \
                mock.patch.object(pipeline, "_classifier_allowed", allowed):
            self.assertEqual(pipeline._resolve_proposals(["vulva", "pussy", "made_up", "artist_x", "anus"]),
                             ["pussy", "anus"])

    def test_prompt_carries_contract_and_marker(self):
        from psq_rag.llm import propose, select

        self.assertTrue(propose.TAGS_PROMPT.startswith("You convert an image description into e621 tags"))
        reply = mock.Mock(content='{"tags": ["fox"]}')
        llm = mock.Mock(invoke=mock.Mock(return_value=reply))
        with mock.patch("rodent.llm.chat_model", return_value=llm), \
                mock.patch.dict(os.environ, {"RODENT_DEEPSEEK_MODEL": "deepseek-chat"}):
            self.assertEqual(propose.llm_propose_tags("a fox"), ["fox"])
        (system, human) = llm.invoke.call_args.args[0]
        self.assertTrue(system[1].startswith(select.DEEPSEEK_CONTRACT))
        self.assertIn('"tags"', system[1])
        self.assertEqual(human[1], "a fox")

    def test_failure_is_no_proposals(self):
        from psq_rag.llm import propose

        with mock.patch("rodent.llm.chat_model", side_effect=RuntimeError("down")):
            logs = []
            self.assertEqual(propose.llm_propose_tags("a fox", logs.append), [])
        self.assertIn("RuntimeError", logs[0])


class SelectPromptVariantTest(unittest.TestCase):
    def test_explicit_variant_is_upstreams(self):
        from psq_rag.llm import select

        with mock.patch.dict(os.environ, {"PSQ_SELECT_PROMPT_VARIANT": "explicit"}):
            self.assertIs(select._get_select_system_template(), select.SELECT_SYSTEM_TEMPLATE)
            self.assertIs(select._get_select_user_template(), select.USER_TEMPLATE)

    def test_default_is_implied_with_allowance(self):
        from psq_rag.llm import select

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PSQ_SELECT_PROMPT_VARIANT", None)
            system = select._get_select_system_template().format(N=3)
            user = select._get_select_user_template().format(
                image_description="a fox", candidate_lines="1. fox", per_call_budget=3)
        self.assertTrue(system.startswith(select.DEEPSEEK_CONTRACT))
        self.assertTrue(select.STRUCTURAL_SYSTEM_TEMPLATE.startswith(select.DEEPSEEK_CONTRACT))
        # deepseek-chat (the default) gets no marker; a reasoner does.
        self.assertNotIn("角色沉浸要求", user)
        with mock.patch.dict(os.environ, {"RODENT_DEEPSEEK_MODEL": "deepseek-reasoner"}):
            self.assertTrue(select._get_select_user_template().endswith(select.DEEPSEEK_MARKER))
            self.assertEqual(select.marker_for_model(), select.DEEPSEEK_MARKER)
        with mock.patch.dict(os.environ, {"RODENT_DEEPSEEK_MODEL": "deepseek-chat"}):
            self.assertEqual(select.marker_for_model(), "")
        self.assertIn("strongly implies", system)
        self.assertIn('"selections"', system)
        self.assertIn("strongly implies", user)

    def test_contract_files(self):
        from psq_rag.llm import select

        self.assertIn("Forbidden hedge patterns", select.DEEPSEEK_CONTRACT)
        self.assertTrue(select.DEEPSEEK_MARKER.strip().startswith("【角色沉浸要求】"))
        for text in (select.DEEPSEEK_CONTRACT, select.DEEPSEEK_MARKER):
            self.assertNotIn("{", text)
            self.assertNotIn("}", text)

class BatchItemsTest(unittest.TestCase):
    def test_set_files_and_items_files(self):
        import tempfile
        from rodent.batch import load_items

        with tempfile.TemporaryDirectory() as d:
            set_path = os.path.join(d, "n30.json")
            items_path = os.path.join(d, "items.json")
            for path, rows in ((set_path, [{"id": 1, "text": "a fox", "gt": ["fox"]}]),
                               (items_path, [{"set": "x", "id": 2, "text": "a cat"}])):
                with open(path, "w") as f:
                    json.dump(rows, f)
            self.assertEqual(load_items([set_path, items_path]),
                             [{"set": "n30", "id": 1, "text": "a fox"}, {"set": "x", "id": 2, "text": "a cat"}])


def _era_table(d):
    import gzip

    path = os.path.join(d, "era.json.gz")
    data = {"tags": [["young_adult", 0, 105], ["canine", 5, 900], ["gone", 0, 0], ["loop_a", 0, 0]],
            "aliases": [["k9", "canine"]],
            "renames": [["adult", "young_adult"], ["loop_a", "loop_b"], ["loop_b", "loop_a"]]}
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    return path


class EraTest(unittest.TestCase):
    def test_lookup_direct_alias_rename_and_missing(self):
        import tempfile
        from rodent.era import EraTable

        with tempfile.TemporaryDirectory() as d:
            t = EraTable(_era_table(d))
        self.assertEqual(t.lookup("canine"), {"era": "canine", "category": 5, "n": 900})
        self.assertEqual(t.lookup("k9")["era"], "canine")
        self.assertEqual(t.lookup("adult")["era"], "young_adult")
        self.assertIsNone(t.lookup("gone"))
        self.assertIsNone(t.lookup("loop_a"))
        self.assertIsNone(t.lookup("never_heard_of"))


class ScoreTest(unittest.TestCase):
    def test_micro_scores_on_era_names(self):
        import tempfile
        from eval.score import Scorer
        from rodent.era import EraTable

        with tempfile.TemporaryDirectory() as d:
            scorer = Scorer(EraTable(_era_table(d)), nsfw=set())
        gt = {"1": {"young_adult", "canine"}}
        # "adult" is young_adult's current name and k9 an alias of canine: both hit.
        out = scorer.score("set", gt, {"1": {"adult", "k9", "made_up"}})
        self.assertEqual((out["P"], out["R"], out["F1"], out["invented"]), (1.0, 1.0, 1.0, 1))
        out = scorer.score("set", gt, {"1": {"canine"}})
        self.assertEqual((out["P"], out["R"]), (1.0, 0.5))
        self.assertEqual(out["R_species"], 1.0)

class ReproductionTest(unittest.TestCase):
    def test_reference_files_are_consistent(self):
        from training.fetch_data import read_hashes

        source = read_hashes("source_sha256.txt")
        built = read_hashes("built_sha256.txt")
        content = read_hashes("built_content_sha256.txt")
        self.assertEqual(len(source), 219)
        self.assertEqual(sum(p.startswith("era_src/") for p in source), 4)
        self.assertEqual(sum(p.startswith("lode/") for p in source), 214)
        self.assertIn("ce/train.jsonl.gz", source)
        self.assertNotIn("lode/2024-03_grouped.jsonl", source)
        # Plain files hash the same raw and as content.
        for path in ("mix_full/splits/val.jsonl", "mix_full/splits/test.jsonl", "mix_full/meta.json"):
            self.assertEqual(built[path], content[path])
        months = [l for l in open(os.path.join("training", "reference", "lode_months.txt")).read().split() if l]
        self.assertEqual(sorted("lode/" + os.path.basename(m) for m in months), sorted(p for p in source if p.startswith("lode/")))
        with open(os.path.join("training", "reference", "exclude_ids.json")) as f:
            excluded = {str(i) for i in json.load(f)}
        test_ids = set()
        for name in ("n30", "ce50", "lode_sfw30", "lode_nsfw50"):
            with open(os.path.join("eval", "sets", f"{name}.json")) as f:
                test_ids |= {str(r["id"]) for r in json.load(f)}
        self.assertEqual(excluded, test_ids)

    def test_content_hash_ignores_gzip_header(self):
        import gzip
        import hashlib
        import tempfile
        from pathlib import Path
        from training.verify_build import content_sha256

        with tempfile.TemporaryDirectory() as d:
            for i, mtime in enumerate((1, 2)):
                with open(os.path.join(d, f"{i}.jsonl.gz"), "wb") as raw, \
                        gzip.GzipFile(fileobj=raw, mode="wb", mtime=mtime) as f:
                    f.write(b"same rows\n")
            a, b = Path(d, "0.jsonl.gz"), Path(d, "1.jsonl.gz")
            self.assertNotEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(content_sha256(a), content_sha256(b))
            self.assertEqual(content_sha256(a), hashlib.sha256(b"same rows\n").hexdigest())

class UnwantedTagsTest(unittest.TestCase):
    RELEASE_PATTERN = "(young|cub|child|loli|shota|teen|baby|infant|toddler|^kid|_kid|minor|underage)"

    def test_shipped_list_is_the_release_rule(self):
        from training import build_dataset
        from training.verify_build import unwanted_is_release

        self.assertEqual(build_dataset.load_unwanted(os.path.join("training", "unwanted_tags.txt")).pattern,
                         self.RELEASE_PATTERN)
        self.assertTrue(unwanted_is_release())

    def test_custom_list_drops_matching_posts(self):
        import tempfile
        from training import build_dataset

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "unwanted.txt")
            with open(path, "w") as f:
                f.write("# comment\n\nloli\nscat|feces\n")
            pattern = build_dataset.load_unwanted(path)
            with open(os.path.join(d, "empty.txt"), "w") as f:
                f.write("# nothing\n\n")
            with self.assertRaises(SystemExit):
                build_dataset.load_unwanted(os.path.join(d, "empty.txt"))
        row = {"response_finish_reason": "STOP", "brief_summary": "x", "tag_string": "fox scat solo"}
        with mock.patch.object(build_dataset, "UNWANTED", pattern):
            self.assertFalse(build_dataset.usable(row))
            self.assertTrue(build_dataset.usable({**row, "tag_string": "fox solo"}))

class EraOutputTest(unittest.TestCase):
    def test_output_tags_get_era_names(self):
        import tempfile
        from rodent import pipeline

        with tempfile.TemporaryDirectory() as d:
            path = _era_table(d)
            pipeline._era_table.cache_clear()
            with mock.patch.object(pipeline, "ERA_TABLE_PATH", path):
                tags, dropped = pipeline.to_era_names(["adult", "k9", "canine", "made_up", "young_adult"])
            pipeline._era_table.cache_clear()
        # adult -> young_adult (rename), k9 -> canine (alias), duplicates collapse.
        self.assertEqual(tags, ["young_adult", "canine"])
        self.assertEqual(dropped, ["made_up"])

    def test_no_table_passes_tags_through(self):
        from rodent import pipeline

        pipeline._era_table.cache_clear()
        with mock.patch.object(pipeline, "ERA_TABLE_PATH", "/nonexistent/era.json.gz"):
            self.assertEqual(pipeline.to_era_names(["fox", "made_up"]), (["fox", "made_up"], []))
        pipeline._era_table.cache_clear()

class VisualTagsTest(unittest.TestCase):
    def test_non_visual_tags_are_filtered(self):
        from rodent import pipeline

        types = {"animated": "meta", "2022": "meta", "16:9": "meta", "url": "meta", "short_playtime": "meta",
                 "3d_animation": "meta", "sketch": "meta", "monochrome": "meta", "english_text": "meta",
                 "digital_media_(artwork)": "meta", "eyes": "invalid", "sibling_(lore)": "lore",
                 "fox": "species", "smile": "general"}
        with mock.patch.object(pipeline, "get_tag_type_name", types.get):
            visual = {t for t in types if pipeline.is_visual(t)}
        self.assertEqual(visual, {"sketch", "monochrome", "english_text", "digital_media_(artwork)", "fox", "smile"})


if __name__ == "__main__":
    unittest.main()
