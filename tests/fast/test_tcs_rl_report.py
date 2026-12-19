import json

from experiments.tcs_async_rl.analyze_rl import batch_label, setup_paragraphs


def test_resumed_batch_labels_keep_the_native_id_and_distinguish_export_from_update():
    batch = {"rollout_ids": [15], "optimizer_update_observed": False}
    assert batch_label(batch) == "Rollout 15 (no update recorded)"
    batch["optimizer_update_observed"] = True
    assert batch_label(batch) == "Rollout 15 (update recorded)"


def write_setup(directory, *, answers, effort, method):
    (directory / "setup").mkdir(exist_ok=True)
    (directory / "setup/training-hyperparameters.json").write_text(
        json.dumps({"model": {"repo_id": "example/frozen-model"}})
    )
    (directory / "resolved-config.json").write_text(json.dumps({
        "args": {"n_samples_per_prompt": answers, "global_batch_size": 256,
                 "policy_loss_type": "cispo", "actor_num_nodes": 1,
                 "actor_num_gpus_per_node": 2, "rollout_num_gpus": 6,
                 "rollout_max_response_len": 90000,
                 "apply_chat_template_kwargs": {"enable_thinking": True}},
        "judge": {"primary_model": "gpt-6-luna", "reasoning_effort": effort},
        "judge_runtime": {"grading_method": method},
    }))


def test_current_report_uses_actual_eight_answer_high_effort_reference_judge(tmp_path):
    write_setup(tmp_path, answers=8, effort="high", method="reference_guided")
    text = "\n".join(setup_paragraphs(tmp_path))
    assert "The generator is example/frozen-model" in text
    assert "8 answers per problem and 32 problem draws" in text
    assert "gpt-6-luna at high effort" in text
    assert "one labeled-reference presentation" in text
    assert "medium effort" not in text and "anonymous answer orders" not in text


def test_historical_pair_judge_reports_its_own_settings(tmp_path):
    write_setup(tmp_path, answers=32, effort="medium", method="anonymous_pair")
    text = "\n".join(setup_paragraphs(tmp_path))
    assert "32 answers per problem and 8 problem draws" in text
    assert "gpt-6-luna at medium effort" in text and "both anonymous answer orders" in text


def test_absent_setup_does_not_invent_experimental_settings(tmp_path):
    assert "No model, sampling or judge setting is inferred" in setup_paragraphs(tmp_path)[0]
