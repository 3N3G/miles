import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.judge_client import (
    BEDROCK_CHAT,
    BEDROCK_LUNA,
    BEDROCK_VARIABLE,
    judge_settings,
    request_chat,
)
from experiments.tcs_async_rl.rl_smoke import validate_judge_qualification
from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.reward_service import MultiScorer, Scorer
from experiments.tcs_async_rl.rl_inputs import question_set_key
from experiments.tcs_async_rl.strategy_pilot import HERE


@pytest.mark.parametrize("collection", [False, True])
def test_bedrock_refreshes_before_new_grades_and_preserves_cached_grades(tmp_path, collection):
    row = {"problem": "question", "answer": "reference", "rubric": "criteria"}
    bundle = {"questions": [row], "question_set_key": question_set_key([row])}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(bundle if collection else row))
    source = tmp_path / "unused"
    service = MultiScorer if collection else Scorer
    request = {"question_key": question_key(row), "final_answer": "first"}
    with (
        patch("experiments.tcs_async_rl.reward_service.load_credentials") as load,
        patch("experiments.tcs_async_rl.reward_service.grade_one") as grade,
    ):
        load.side_effect = [{BEDROCK_VARIABLE: v} for v in ("startup", "after-wait", "rotated")] + [{}]
        grade.return_value = {"candidate": {"score": 2}}
        scorer = service(
            input_file=path,
            directory=tmp_path / "judging",
            config_path=HERE / "judge_reference_v5_bedrock_20261217.json",
            key_file=source,
        )
        assert load.call_count == 1

        async def check():
            first = await scorer.score(request)
            assert first["reward"] == 2
            assert await scorer.score(request) == first
            await scorer.score({**request, "final_answer": "second"})
            with pytest.raises(KeyError):
                await scorer.score({**request, "final_answer": "missing credential"})

        asyncio.run(check())
        assert [c.kwargs["key"] for c in grade.call_args_list] == ["after-wait", "rotated"]
        assert load.call_count == 4
        load.assert_called_with(source, variables={BEDROCK_VARIABLE})


def test_frozen_route_preserves_scoring_and_solver():
    for stem in ("checkpoint_screen_strategy_before", "rl_strategy"):
        old, _ = load_configs(HERE / f"{stem}_v1.json")
        new, _ = load_configs(HERE / f"{stem}_bedrock_v1.json")
        validate_judge_qualification(new, HERE)
        old_run, new_run = (v["artifact_archive"]["run_id"] for v in (old, new))
        assert json.loads(json.dumps(old["overrides"]).replace(old_run, new_run)) == new["overrides"]
        for name in ("scope", "dataset_sha256", "training_config", "allocation", "dataset_contract"):
            assert old[name] == new[name]
        old_judge, new_judge = (json.loads((HERE / v["judge_config"]).read_text()) for v in (old, new))
        assert {k for k in old_judge if old_judge[k] != new_judge[k]} == {
            "endpoint",
            "pricing_source",
            "input_usd_per_million",
            "output_usd_per_million",
        }
        assert judge_settings(HERE / new["judge_config"], new_judge)["api_key_env"] == BEDROCK_VARIABLE
        assert judge_settings(HERE / old["judge_config"], old_judge)["api_key_env"] == "OPENAI_API_KEY"


def test_bedrock_route_is_pinned_and_does_not_mutate_payload():
    payload = {"model": "gpt-6-luna", "reasoning_effort": "high", "messages": []}
    with patch("urllib.request.build_opener") as build, patch("urllib.request.urlopen") as direct:
        mock = MagicMock()
        mock.read.return_value = json.dumps({"model": BEDROCK_LUNA}).encode()
        build.return_value.open.return_value.__enter__.return_value = mock
        result = request_chat(payload, key="fixture", endpoint=BEDROCK_CHAT)
        request = build.return_value.open.call_args.args[0]
        assert request.full_url == BEDROCK_CHAT
        assert json.loads(request.data) == {**payload, "model": BEDROCK_LUNA}
        assert result["bedrock_profile"] == BEDROCK_LUNA and payload["model"] == "gpt-6-luna"
        with pytest.raises(ValueError):
            request_chat(payload, key="fixture", endpoint=BEDROCK_CHAT + ".invalid")
        with pytest.raises(ValueError):
            request_chat({"model": "other"}, key="fixture", endpoint=BEDROCK_CHAT)
        mock.read.return_value = b'{"model":"other"}'
        with pytest.raises(ValueError):
            request_chat(payload, key="fixture", endpoint=BEDROCK_CHAT)
        direct.assert_not_called()
