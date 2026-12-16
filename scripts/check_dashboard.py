import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from threading import Timer
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ["q_learning", "sarsa", "dqn", "ppo"]


def open_details(page, selector):
    details = page.locator(selector)
    if details.get_attribute("open") is None:
        details.locator("summary").first.click()


def choose_setting(page, field, value):
    page.locator("#configure").click()
    if field in ("evaluation-floor", "fleet-case", "fleet-policy-mode"):
        open_details(page, "#replay-settings")
    page.locator(f"#{field}").select_option(value)
    page.locator("#close-config").click()


def preview_warehouse(page):
    expect(page.locator("#warehouse-preview")).to_have_count(0)
    open_details(page, "#trace-details")


def canvas_pixel(locator, horizontal, vertical):
    return locator.evaluate("""(canvas, [horizontal, vertical]) =>
        Array.from(canvas.getContext("2d").getImageData(
            Math.floor(horizontal / 500 * canvas.width),
            Math.floor(vertical / 500 * canvas.height), 1, 1
        ).data)""", [horizontal, vertical])


def check_map_styles(page):
    canvas = page.locator("#map")
    map_key = page.locator("#map-key-heading")
    perimeter = canvas_pixel(canvas, 55, 55)
    assert perimeter == [70, 81, 77, 255], "Expected the V0 perimeter wall"
    map_key.click()
    expect(page.locator("#map-key-parcel")).to_be_visible()
    expect(page.locator("#map-key-home")).to_be_visible()

    environments = (
        "stocked_racks", "charging_dock", "pack_and_stage", "multiple_layouts",
        "shared_aisles", "two_learning_robots", "continuous_fulfillment",
    )
    for version, environment in enumerate(environments, start=1):
        choose_setting(page, "environment", environment)
        assert canvas_pixel(canvas, 55, 55) == perimeter, f"V{version} perimeter differs from V0"
        expect(page.locator("#map-key-parcel")).to_be_hidden()
        expect(page.locator("#map-key-dock-label")).to_have_text("Outbound staging" if version >= 3 else "Delivery dock")
    expect(page.locator("#second-robot-key")).to_be_visible()
    expect(page.locator("#map-key-outbound")).to_be_hidden()
    choose_setting(page, "environment", "navigation")
    map_key.click()


def check_policy_replay(page):
    page.locator("#replay").click()
    expect(page.locator("#floor-heading")).to_have_text("Trained policy replay", timeout=15000)
    open_details(page, "#replay-evaluation")
    open_details(page, "#trace-details")


def check_reward_weights(page):
    page.locator("#configure").click()
    open_details(page, "#reward-settings")
    environment = page.locator("#environment")
    delivery = page.locator("#reward-weight-delivery_reward")
    time = page.locator("#reward-weight-time_cost")
    blocked = page.locator("#reward-weight-blocked_cost")
    failure = page.locator("#reward-weight-failure_cost")
    selections = environment.locator("option").evaluate_all("(options) => options.map((option) => option.value)")
    for selection in selections:
        environment.select_option(selection)
        shift = selection == "continuous_fulfillment"
        expect(delivery).to_have_value("50" if shift or selection == "two_learning_robots" else "100")
        expect(time).to_have_value("0.2")
        expect(page.locator("#reward-weight-energy_cost")).to_have_value("0.05")
        expect(blocked).to_have_value("0" if shift else "1")
        expect(failure).to_have_value("50" if shift else "100")

    delivery.fill("75")
    time.fill("0")
    page.locator("#reward-weight-pickup_reward").fill("5")
    page.locator("#reward-weight-packing_reward").fill("20")
    page.locator("#reward-weight-queue_reward").fill("7")
    page.locator("#reward-weight-return_reward").fill("11")
    page.locator("#reward-weight-charge_reward").fill("3")
    page.locator("#algorithm").select_option("sarsa")
    page.locator("#sarsa-update-steps").fill("3")
    page.locator("#local-peer-state").select_option("adjacent")
    page.locator("#reward-assignment").select_option("individual")
    page.locator("#shift-charge").select_option("varied")
    environment.select_option("navigation")
    expect(delivery).to_have_value("100")
    environment.select_option("continuous_fulfillment")
    expect(delivery).to_have_value("75")
    page.locator("#episodes").fill("25")
    page.locator("#start-config").click()
    expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
    records = exported_episodes(page)
    assert {record["weight_delivery_reward"] for record in records} == {"75"}
    assert {record["weight_time_cost"] for record in records} == {"0"}
    assert {record["weight_pickup_reward"] for record in records} == {"5"}
    assert {record["weight_packing_reward"] for record in records} == {"20"}
    assert {record["weight_queue_reward"] for record in records} == {"7"}
    assert {record["weight_return_reward"] for record in records} == {"11"}
    assert {record["weight_charge_reward"] for record in records} == {"3"}
    assert {record["local_peer_state"] for record in records} == {"true"}
    assert {record["individual_rewards"] for record in records} == {"true"}
    assert {record["varied_shift_charge"] for record in records} == {"true"}
    assert all(float(record["reward_time"]) == 0 for record in records)
    check_policy_replay(page)
    page.locator("#reference").click()
    expect(page.locator("#trace-title")).to_contain_text("Centralized dispatch reference")
    scrubber = page.get_by_role("slider", name="Trace tick")
    for tick in range(1, int(scrubber.get_attribute("max")) + 1):
        scrubber.fill(str(tick))
        if page.locator("[data-term='Delivery']").inner_text() == "+75":
            break
    else:
        raise AssertionError("Expected a staged order to earn the configured reward in the dispatch reference")

    page.locator("#configure").click()
    page.locator("#reset-reward-weights").click()
    expect(delivery).to_have_value("50")
    expect(time).to_have_value("0.2")
    page.locator("#close-config").click()

    open_details(page, "#study-evaluation")
    page.locator("#evaluate-study").click()
    expect(page.locator("#study-status")).to_have_text(re.compile(r"^Seed \d+ passed \d+ of 4 cases\.$"))
    with page.expect_download() as download:
        page.locator("#export-study").click()
    result = json.loads(Path(download.value.path()).read_text(encoding="utf-8"))
    assert result["config"]["sarsa_update_steps"] == 3
    expected = subprocess.run([sys.executable, "-B", "-c", """
import json, sys
from dashboard_api import DashboardSession
session = DashboardSession()
config = json.load(sys.stdin)
run_id = session.dispatch('start', config)['run_id']
session.run.advance(session.run.total)
print(json.dumps(session.dispatch('study-evaluate', {'run_id': run_id, 'panel': 'replication'})))
"""], input=json.dumps(result["config"]), text=True, capture_output=True, check=True)
    assert result["evaluation"] == json.loads(expected.stdout)

    page.locator("#configure").click()
    page.get_by_text("Reproduce a study run", exact=True).click()
    study_config = page.locator("#study-config")
    study_status = page.locator("#study-config-status")
    study_config.fill(json.dumps({**result, "config": {**result["config"], "unknown_setting": 1}}))
    page.locator("#load-study-config").click()
    expect(study_status).to_contain_text("Unsupported training settings: unknown_setting")
    study_config.fill(json.dumps({**result, "config": {
        **result["config"], "reward_weights": {**result["config"]["reward_weights"], "unknown_reward": 1},
    }}))
    page.locator("#load-study-config").click()
    expect(study_status).to_contain_text("Unsupported reward weights: unknown_reward")
    study_config.fill(json.dumps({**result, "provenance": {"simulator_sha256": "different"}}))
    page.locator("#load-study-config").click()
    expect(study_status).to_contain_text("recorded with a different simulator version")
    study_config.fill(json.dumps(result))
    page.locator("#load-study-config").click()
    expect(study_status).to_contain_text("Loaded the settings for seed")
    expect(page.locator("#reward-weight-pickup_reward")).to_have_value("5")
    expect(page.locator("#reward-weight-packing_reward")).to_have_value("20")
    expect(page.locator("#sarsa-update-steps")).to_have_value("3")
    page.locator("#start-config").click()
    expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
    assert exported_episodes(page) == records
    open_details(page, "#study-evaluation")
    page.locator("#evaluate-study").click()
    expect(page.locator("#study-status")).to_have_text(re.compile(r"^Seed \d+ passed \d+ of 4 cases\.$"))
    with page.expect_download() as reproduced:
        page.locator("#export-study").click()
    assert json.loads(Path(reproduced.value.path()).read_text(encoding="utf-8")) == result

    page.locator("#configure").click()
    factored = {**result["config"], "sarsa_update_steps": 1, "factored_sarsa": True, "select_v7_checkpoint": True}
    study_config.fill(json.dumps({**result, "config": factored, "evaluation": {"panel": "shift-development"}}))
    page.locator("#load-study-config").click()
    expect(study_status).to_contain_text("Loaded the settings for seed")
    expect(page.locator("#sarsa-values")).to_have_value("factored")
    expect(page.locator("#sarsa-update-setting")).to_be_hidden()
    expect(page.locator("#v7-checkpoint")).to_have_value("development")
    page.locator("#start-config").click()
    expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
    assert {record["factored_sarsa"] for record in exported_episodes(page)} == {"true"}
    expect(page.locator("#study-panel")).to_have_value("shift-development")
    page.locator("#evaluate-study").click()
    expect(page.locator("#study-status")).to_have_text(
        re.compile(r"^Seed \d+ passed \d+ of 12 cases using the policy from episode 25\.$")
    )
    with page.expect_download() as factored_download:
        page.locator("#export-study").click()
    factored_result = json.loads(Path(factored_download.value.path()).read_text(encoding="utf-8"))
    assert factored_result["config"]["factored_sarsa"] is True
    assert factored_result["config"]["select_v7_checkpoint"] is True
    assert factored_result["evaluation"]["checkpoint_episode"] == 25
    assert "sarsa_update_steps" not in factored_result["config"]
    return result["provenance"]


def check_charging_study_import(page, provenance):
    page.locator("#configure").click()
    study_config = page.locator("#study-config")
    study_status = page.locator("#study-config-status")
    phase_v2 = {
        "environment": "charging_dock", "algorithm": "sarsa", "seed": 7901, "episodes": 25,
        "battery_protocol": "varied", "charge_bucket": 4,
        "alpha": 0.25, "gamma": 0.99, "epsilon_min": 0.05, "decay_fraction": 0.8, "initial_q": 0,
        "reward_weights": dict(delivery_reward=200, time_cost=0.2, energy_cost=0.05, blocked_cost=1,
                               failure_cost=75, pickup_reward=30),
    }
    study_config.fill(json.dumps({
        "config": phase_v2, "provenance": provenance, "evaluation": {"panel": "charging-validation"},
    }))
    page.locator("#load-study-config").click()
    expect(study_status).to_contain_text("Loaded the settings for seed 7901")
    expect(page.locator("#battery-protocol")).to_have_value("varied")
    expect(page.locator("#charge-bucket")).to_have_value("4")
    page.locator("#start-config").click()
    expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
    charging_records = exported_episodes(page)
    assert len({record["initial_charge"] for record in charging_records}) > 2
    assert {record["charge_bucket"] for record in charging_records} == {"4"}
    open_details(page, "#study-evaluation")
    expect(page.locator("#study-panel")).to_have_value("charging-validation")
    page.locator("#evaluate-study").click()
    expect(page.locator("#study-status")).to_have_text(re.compile(r"^Seed 7901 passed \d+ of 8 cases\.$"))


def check_config_presets(page, url):
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(url)
    expect(page.locator("#status")).to_have_text("Ready", timeout=25000)

    def open_presets():
        page.locator("#configure").click()
        open_details(page, ".config-presets")

    phase = page.locator("#environment")
    name = page.get_by_label("Configuration name")
    presets = page.locator("#saved-presets")
    preset_status = page.locator("#preset-status")
    seed = page.locator("#seed")
    batch = page.locator("#monitor-batch")
    reward_weight = page.locator("#reward-weight-energy_cost")
    load = page.get_by_role("button", name="Load", exact=True)

    open_presets()
    expect(presets).to_be_disabled()
    page.locator("#algorithm").select_option("dqn")
    page.locator("#episodes").fill("30")
    seed.fill("123")
    open_details(page, "#advanced-settings")
    page.locator("#hyperparameter-epsilon_min").fill("0.27")
    open_details(page, "#reward-settings")
    reward_weight.fill("0.35")
    open_details(page, ".monitor-settings")
    batch.select_option("200")
    name.fill("Baseline")
    name.press("Enter")
    expect(preset_status).to_have_text("Saved “Baseline” in this browser.")
    expect(page.locator("#status")).to_have_text("Ready")
    seed.fill("456")
    name.fill("Alternative")
    page.get_by_role("button", name="Save", exact=True).click()
    expect(presets.locator("option")).to_have_text(["Choose a configuration", "Alternative", "Baseline"])

    phase.select_option("multiple_layouts")
    expect(presets).to_be_disabled()
    expect(page.locator("#preset-phase")).to_have_text("Saved for V4 · Multiple layouts")
    page.locator("#layout-training").select_option("original")
    name.fill("Baseline")
    name.press("Enter")
    expect(preset_status).to_have_text("Saved “Baseline” in this browser.")

    page.evaluate("""() => localStorage.setItem(
        "warehouse-rl-lab:presets:v1:navigation:legacy",
        JSON.stringify({name: "Legacy configuration", values: {algorithm: "reinforce"}})
    )""")
    page.reload()
    expect(page.locator("#status")).to_have_text("Ready", timeout=25000)
    open_presets()
    expect(presets.locator("option")).to_have_text(["Choose a configuration", "Alternative", "Baseline"])
    presets.select_option(label="Baseline")
    load.click()
    expect(preset_status).to_have_text("Loaded “Baseline” for the next run.")
    expect(seed).to_have_value("123")
    expect(page.locator("#episodes")).to_have_value("30")
    expect(page.locator("#algorithm")).to_have_value("dqn")
    expect(page.locator("#hyperparameter-epsilon_min")).to_have_value("0.27")
    expect(reward_weight).to_have_value("0.35")
    expect(batch).to_have_value("200")

    phase.select_option("multiple_layouts")
    expect(presets.locator("option")).to_have_text(["Choose a configuration", "Baseline"])
    presets.select_option(label="Baseline")
    load.click()
    expect(page.locator("#layout-training")).to_have_value("original")
    expect(seed).to_have_value("456")
    expect(page.locator("#status")).to_have_text("Ready")


def save_training_run(page, name):
    expect(page.locator("#status")).to_have_text("Complete")
    archive = page.locator("#run-archive")
    expect(archive).to_be_visible()
    page.locator("#run-name").fill(name)
    page.locator("#run-notes").fill("Saved from the browser smoke check")
    page.locator("#save-run").click()
    status = page.locator("#run-save-status")
    expect(status).to_contain_text(f"Saved “{name}”.", timeout=15000)
    factory_href = status.locator("a").get_attribute("href")
    assert factory_href and factory_href.startswith("/?run=")
    return factory_href


def check_hosted_archive_limit(context, url, archive, maximum_episodes):
    headers = {"X-Preview-Identity": "archive-limit-check"}
    archive["run_id"] = "f" * 32
    archive["name"] = "Episode limit sample"
    archive["config"]["episodes"] = maximum_episodes
    archive["summary"]["episodes"] = maximum_episodes
    archive["history"] = [
        {"episode": index + 1, "reward": 0, "steps": 1, "outcome": "timeout"}
        for index in range(maximum_episodes)
    ]
    response = context.request.post(f"{url}/api/runs", headers=headers, data={"archive": archive})
    assert response.status == 201, response.text()
    saved_url = f"{url}/api/runs/{archive['run_id']}"
    response = context.request.get(saved_url, headers=headers)
    assert response.ok and len(response.json()["archive"]["history"]) == maximum_episodes

    archive["run_id"] = "e" * 32
    archive["config"]["episodes"] += 1
    archive["summary"]["episodes"] += 1
    archive["history"].append({"episode": maximum_episodes + 1, "reward": 0, "steps": 1, "outcome": "timeout"})
    response = context.request.post(f"{url}/api/runs", headers=headers, data={"archive": archive})
    assert response.status == 400, response.text()


def check_public_runs(browser, page, url, saved_name, saved_url, phase_order):
    owner = page.context.request
    other = {"X-Preview-Identity": "other-owner"}
    anonymous = {"X-Preview-Identity": "anonymous"}
    publication_url = f"{saved_url}/publication"
    public_library_url = f"{url}/api/public-runs"
    assert owner.get(public_library_url, headers=anonymous).json() == {"runs": []}
    assert owner.post(publication_url, headers=anonymous, data={"published": True}).status == 401
    assert owner.post(publication_url, headers=other, data={"published": True}).status == 404
    other_archive = {**owner.get(saved_url).json()["archive"], "run_id": uuid4().hex}
    assert owner.post(f"{url}/api/runs", headers=other, data={"archive": other_archive}).status == 201
    other_publication_url = f"{url}/api/runs/{other_archive['run_id']}/publication"

    page.get_by_role("row").filter(has_text=saved_name).get_by_role("button", name="Review").click()
    expect(page.get_by_role("button", name="Publish run", exact=True)).to_be_visible()
    page.get_by_role("button", name="Publish run", exact=True).click()
    public_link = page.get_by_role("link", name="Open public page")
    expect(public_link).to_be_visible()
    public_search = public_link.get_attribute("href")
    public_id = public_search.split("=")[1]
    public_url = f"{public_library_url}/{public_id}"
    published_archive = owner.get(public_url, headers=anonymous).json()["archive"]
    assert "notes" not in published_archive and "policy" not in published_archive and "run_id" not in published_archive
    assert published_archive["study_panel"] == "shift-development"
    assert "policy" not in owner.get(f"{public_url}?sandbox=1", headers=anonymous).json()["archive"]
    assert owner.delete(public_url, headers=anonymous).status == 405
    assert owner.post(publication_url, data={"published": True}).json()["public_id"] == public_id

    phase = ("navigation", "stocked_racks", "charging_dock", "pack_and_stage", "multiple_layouts",
             "shared_aisles", "two_learning_robots", "continuous_fulfillment").index(published_archive["config"]["environment"])
    factory_url = f"{url}/?phase={phase}"
    owner_run_id = saved_url.rsplit("/", 1)[1]
    other_public_id = owner.post(other_publication_url, headers=other, data={"published": True}).json()["public_id"]
    picker_page = page.context.new_page()
    try:
        picker_page.goto(factory_url)
        picker_page.locator("#runPanel summary").first.click()
        picker = picker_page.locator("#replay-run")
        expect(picker.locator(f'optgroup[label="My runs"] option[value="run={owner_run_id}"]')).to_have_text(
            f"{saved_name} · Published"
        )
        expect(picker.locator('optgroup[label="Public runs"] option')).to_have_text([saved_name])
        expect(picker.locator(f'option[value="public={public_id}"]')).to_have_count(0)
        expect(picker.locator(f'option[value="public={other_public_id}"]')).to_have_text(saved_name)
        picker.select_option(f"run={owner_run_id}")
        expect(picker_page.locator("#runContext")).to_have_text(f"{saved_name} · Live evaluation")
        picker_page.goto(f"{url}/{public_search}")
        expect(picker_page.locator("#runContext")).to_have_text(f"{saved_name} · Recorded replay")
        expect(picker.locator("option:checked")).to_have_text("Viewing published replay")
    finally:
        picker_page.close()
        assert owner.post(other_publication_url, headers=other, data={"published": False}).ok

    visitor = browser.new_context(extra_http_headers=anonymous, reduced_motion="reduce")
    try:
        visitor_page = visitor.new_page()
        visitor_page.goto(factory_url)
        visitor_page.locator("#runPanel summary").first.click()
        picker = visitor_page.locator("#replay-run")
        expect(picker.locator('optgroup[label="Public runs"] option')).to_have_text([saved_name])
        expect(picker.locator('optgroup[label="My runs"]')).to_have_count(0)
        picker.select_option(f"public={public_id}")
        expect(visitor_page.locator("#runContext")).to_have_text(f"{saved_name} · Recorded replay")
        visitor_page.goto(f"{url}/runs.html")
        expect(visitor_page.locator("#library-status")).to_have_text("1 public run.")
        visitor_page.goto(f"{url}/runs.html{public_search}")
        expect(visitor_page.locator("#detail-name")).to_have_text(saved_name)
        expect(visitor_page.locator("#detail-notes")).to_be_hidden()
        expect(visitor_page.locator("#delete-run")).to_be_hidden()
        expect(visitor_page.locator("#publish-run")).to_be_hidden()
        visitor_page.get_by_role("link", name="Train with these settings").click()
        expect(visitor_page.locator("#run-settings")).to_be_visible(timeout=25000)
        config = published_archive["config"]
        expect(visitor_page.locator("#study-config-status")).to_contain_text(f"Loaded the settings for seed {config['seed']}.")
        expect(visitor_page.locator("#status")).to_have_text("Ready")
        expect(visitor_page.locator("#seed")).to_have_value(str(config["seed"]))
        expect(visitor_page.locator("#episodes")).to_have_value(str(config["episodes"]))
        expect(visitor_page.locator("#study-panel")).to_have_value("shift-development")
        assert json.loads(visitor_page.locator("#study-config").input_value())["config"] == config
        expect(visitor_page.locator("#saved-comparison-link")).to_have_attribute("href", f"/runs.html{public_search}")
        expect(visitor_page.locator("#start-config")).to_be_enabled()
        visitor_page.goto(f"{url}/runs.html{public_search}")
        visitor_page.locator("#detail-factory").click()
        expect(visitor_page.locator("#runContext")).to_have_text(f"{saved_name} · Recorded replay")
        expect(visitor_page.locator("#results-link")).to_have_attribute("href", f"/runs.html{public_search}")

        sandbox_url = f"{factory_url}&sandbox=1"
        public_option = picker.locator(f'option[value="public={public_id}"]')
        visitor_page.goto(sandbox_url)
        expect(picker.locator("option")).to_have_count(1)
        assert owner.post(publication_url, headers=other, data={"sandbox_enabled": True}).status == 404
        page.once("dialog", lambda dialog: dialog.accept())
        page.get_by_role("button", name="Allow Live Sandbox").click()
        expect(page.get_by_role("button", name="Disable Live Sandbox")).to_be_visible()
        public_sandbox_archive = owner.get(f"{public_url}?sandbox=1", headers=anonymous).json()["archive"]
        assert public_sandbox_archive["policy"] == other_archive["policy"]
        assert "notes" not in public_sandbox_archive and "run_id" not in public_sandbox_archive
        assert "policy" not in owner.get(public_url, headers=anonymous).json()["archive"]
        visitor_page.goto(sandbox_url)
        expect(picker).to_be_visible()
        expect(public_option).to_have_text(saved_name)
        picker.select_option(f"public={public_id}")
        expect(visitor_page.locator("#runContext")).to_have_text(f"{saved_name} · Live Sandbox")
        visitor_page.get_by_role("button", name="Add Carton").click(timeout=60000)
        expect(visitor_page.locator("#sandbox-status")).to_contain_text("1 parcel ready")
        visitor_page.locator("#play").click()
        expect(visitor_page.locator("#sandbox-policy-backlog")).to_have_text("1")
        expect(visitor_page.locator("#sandbox-ref-backlog")).to_have_text("1")

        page.get_by_role("button", name="Disable Live Sandbox").click()
        expect(page.get_by_role("button", name="Allow Live Sandbox")).to_be_visible()
        assert "policy" not in owner.get(f"{public_url}?sandbox=1", headers=anonymous).json()["archive"]
        visitor_page.goto(sandbox_url)
        expect(picker.locator("option")).to_have_count(1)
    finally:
        visitor.close()

    page.get_by_role("button", name="Unpublish run", exact=True).click()
    expect(public_link).to_be_hidden()
    assert owner.get(public_url, headers=anonymous).status == 404
    page.once("dialog", lambda dialog: dialog.accept())
    page.get_by_role("button", name="Publish all my runs").click()
    expect(page.locator("#library-status")).to_have_text(f"Published {len(phase_order)} runs.")
    public_run_ids = {run["id"] for run in owner.get(public_library_url, headers=anonymous).json()["runs"]}
    assert len(public_run_ids) == len(phase_order) and public_id not in public_run_ids
    assert owner.get(f"{url}/api/runs", headers=other).json()["runs"][0]["public_id"] is None
    library_view = page.locator("#library-view")
    library_view.select_option("public")
    expect(page.locator("#run-rows tr td:first-child")).to_have_text(phase_order)
    library_view.select_option("personal")


def check_saved_run_library(browser, url, records, hosted, maximum_episodes, original_shift_metrics):
    context = browser.new_context(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
    try:
        page = context.new_page()
        page.emulate_media(reduced_motion="no-preference")
        page.goto(url)
        expect(page.locator("#play")).to_have_text("Pause")
        expect(page.locator("#tick")).to_have_attribute("max", "80")
        page.locator("#tick").fill("79")
        page.locator("#speed").select_option("2")
        page.locator("#play").click()
        expect(page.locator("#readout")).to_have_text(re.compile(r"^0[0-5] / 80$"))
        expect(page.locator("#play")).to_have_text("Pause")
        page.emulate_media(reduced_motion="reduce")
        page.goto(url)
        expect(page.get_by_role("heading", name=re.compile("Factory Studio.*Reference demo"))).to_be_visible()
        expect(page.locator("#play")).to_have_text("Play")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        navigation = page.get_by_role("navigation", name="Site navigation")
        expect(navigation.get_by_role("link")).to_have_text(["Factory Display", "Phase Guide", "Train", "Saved Runs"])
        expect(navigation.locator('[aria-current="page"]')).to_have_text("Factory Display")
        navigation.get_by_role("link", name="Phase Guide").click()
        expect(page.get_by_role("heading", name="Phase Guide", exact=True)).to_be_visible()
        expect(navigation.locator('[aria-current="page"]')).to_have_text("Phase Guide")
        navigation.get_by_role("link", name="Factory Display", exact=True).click()
        page.locator("#runPanel summary").first.click()
        expect(page.locator("#phase option")).to_have_count(8)
        expect(page.locator("#replay-run option")).to_have_count(2, timeout=20000)
        page.get_by_role("link", name="Saved Runs", exact=True).click()
        expect(page.locator("#library-status")).to_have_text(f"{len(records)} saved runs.")
        newer_phase, first_navigation, latest_navigation = (record[0] for record in records)
        phase_order = [first_navigation, latest_navigation, newer_phase]
        sort = page.get_by_label("Sort by")
        names = page.locator("#run-rows tr td:first-child")
        expect(sort).to_have_value("phase")
        expect(names).to_have_text(phase_order)
        sort.select_option("newest")
        expect(names).to_have_text([newer_phase, latest_navigation, first_navigation])
        sort.select_option("phase")
        expect(names).to_have_text(phase_order)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        for name, phase, href in records:
            page.get_by_role("row").filter(has_text=name).get_by_role("button", name="Review").click()
            expect(page.locator("#detail-name")).to_have_text(name)
            expect(page.locator("#detail-notes")).to_contain_text("Saved from the browser")
            expect(page.locator("#detail-curve-caption")).to_contain_text(
                "30 episodes" if phase == "Continuous fulfillment" else "25 episodes"
            )
            expect(page.locator("#detail-evaluation")).to_be_visible()
            expect(page.locator("#detail-settings")).to_contain_text("Simulator SHA-256")
            expect(page.locator("#detail-factory")).to_have_attribute("href", href)
            page.locator("#detail-factory").click()
            expect(page.locator("#runContext")).to_have_text(f"{name} · Live evaluation", timeout=20000)
            expect(page.locator("#play")).to_be_enabled(timeout=60000)
            expect(page.locator("#evaluation-status")).to_be_hidden()
            timeline = page.locator("#tick")
            readout = page.locator("#readout")
            horizon = int(readout.inner_text().split(" / ")[1])
            expect(timeline).to_have_attribute("max", str(horizon))
            timeline.fill(str(horizon))
            expect(timeline).to_have_value("0")
            expect(page.locator("#results-link")).to_have_attribute("href", f"/runs.html?{href.split('?')[1]}")
            page.locator("#runPanel summary").first.click()
            expect(page.locator("#phase option:checked")).to_contain_text(phase)
            if phase == "Continuous fulfillment":
                expect(page.locator("#sample option")).to_have_count(4)
                page.locator("#sample").select_option("1")
                expect(page.locator("#play")).to_be_enabled(timeout=60000)
                expect(page.locator("#evaluation-status")).to_be_hidden()
            page.locator("#runPanel summary").first.click()
            page.locator("#play").click()
            expect(readout).to_have_text(re.compile(r"^(?!00)[0-9]+ /"), timeout=15000)
            if phase == "Continuous fulfillment":
                expect(timeline).to_have_attribute("max", "80")
            expect(page.locator("#units button")).to_have_count(2 if phase == "Continuous fulfillment" else 1)
            if phase == "Continuous fulfillment":
                page.locator("#runPanel summary").first.click()
                page.get_by_role("link", name="Live Sandbox", exact=True).click()
                expect(page.locator("#runContext")).to_have_text(f"{name} · Live Sandbox")
                expect(page.locator("#readout")).to_have_text("Tick 0")
                expect(page.get_by_role("button", name="Add Carton")).to_be_visible(timeout=60000)
                page.get_by_role("button", name="Add Carton").click()
                page.get_by_role("button", name="Add Refill").click()
                expect(page.locator("#sandbox-status")).to_contain_text("2 parcels ready")
                page.locator("#play").click()
                page.locator("#runPanel summary").first.click()
                expect(page.locator("#sandbox-comparison")).to_be_visible()
                expect(page.get_by_role("link", name="Exit sandbox", exact=True)).to_be_visible()
                expect(navigation.get_by_role("link")).to_have_text(
                    ["Factory Display", "Phase Guide", "Train", "Saved Runs"]
                )
                expect(page.locator("#scenario")).to_be_hidden()
                expect(page.locator("#sandbox-policy-backlog")).to_have_text("2")
                expect(page.locator("#sandbox-ref-backlog")).to_have_text("2")
                page.get_by_role("button", name="Restart run").click()
                expect(page.locator("#readout")).to_have_text("Tick 0")
                expect(page.locator("#sandbox-policy-backlog")).to_have_text("0", timeout=60000)
                expect(page.locator("#sandbox-ref-backlog")).to_have_text("0")
            page.goto(f"{url}/runs.html")
        saved_name, _, saved_href = records[0]
        saved_id = saved_href.split("=")[1]
        saved_url = f"{url}/api/runs/{saved_id}"
        archive = context.request.get(saved_url).json()["archive"]
        page.get_by_role("row").filter(has_text=saved_name).get_by_role("button", name="Review").click()
        review_metrics = page.locator("#detail-metrics div")
        expect(review_metrics.filter(has_text="Orders staged · last 25").locator("dd")).to_have_text(original_shift_metrics[0])
        expect(review_metrics.filter(has_text="Mean return · last 25").locator("dd")).to_have_text(original_shift_metrics[1])
        expect(review_metrics.filter(has_text="Mean return · all episodes").locator("dd")).not_to_have_text(
            original_shift_metrics[1]
        )
        page.get_by_role("link", name="Reproduce study run").click()
        expect(page.locator("#run-settings")).to_be_visible(timeout=25000)
        expect(page.locator("#study-config-status")).to_contain_text(f"Loaded the settings for seed {archive['config']['seed']}.")
        expect(page.locator("#status")).to_have_text("Ready")
        expect(page.locator("#study-panel")).to_have_value("shift-development")
        page.locator("#start-config").click()
        expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
        page.locator("#open-outcomes").click()
        expect(page.locator("#saved-comparison")).to_be_visible()
        expect(page.locator("#saved-comparison-status")).to_have_text(
            f"Training settings match. Same seed ({archive['config']['seed']}). Simulator version matches."
        )
        expect(page.locator("#compare-saved-count")).to_have_text("30")
        expect(page.locator("#compare-rerun-count")).to_have_text("30")
        for metric, original in zip(("completion", "return"), original_shift_metrics):
            expect(page.locator(f"#compare-saved-{metric}")).to_have_text(original)
            expect(page.locator(f"#compare-rerun-{metric}")).to_have_text(original)
        expect(page.locator("#compare-return-change")).to_have_text("0")
        expect(page.locator("#compare-completion-change")).to_have_text("0 pp")
        assert page.locator("#saved-comparison table").evaluate("(table) => table.scrollWidth <= table.clientWidth + 1")
        page.keyboard.press("Escape")
        open_details(page, "#study-evaluation")
        page.locator("#evaluate-study").click()
        with page.expect_download() as download:
            page.locator("#export-study").click()
        reproduced = json.loads(Path(download.value.path()).read_text(encoding="utf-8"))
        assert reproduced["config"] == archive["config"]
        assert reproduced["evaluation"]["panel"] == archive["study_panel"] == "shift-development"
        older_archive = {**archive, "provenance": {"simulator_sha256": "previous-version"}}
        page.route(saved_url, lambda route: route.fulfill(json={"archive": older_archive}))
        page.goto(f"{url}/train/?reproduce={saved_id}")
        expect(page.locator("#study-config-status")).to_contain_text("Training results may differ.", timeout=25000)
        expect(page.locator("#saved-comparison-status")).to_contain_text("Simulator version differs")
        expect(page.locator("#seed")).to_have_value(str(archive["config"]["seed"]))
        expect(page.locator("#episodes")).to_have_value(str(archive["config"]["episodes"]))
        expect(page.locator("#start-config")).to_be_enabled()
        page.unroute(saved_url)
        page.goto(f"{url}/runs.html")
        if hosted:
            response = context.request.get(f"{url}/api/runs", headers={"X-Preview-Identity": "anonymous"})
            assert response.status == 401
            response = context.request.get(f"{url}/api/runs/{saved_id}", headers={"X-Preview-Identity": "other-owner"})
            assert response.status == 404
            assert context.request.get(
                f"{url}/api/runs", headers={"X-Preview-Identity": "other-owner"},
            ).json() == {"runs": []}
            assert context.request.delete(saved_url, headers={"X-Preview-Identity": "anonymous"}).status == 401
            assert context.request.delete(saved_url, headers={"X-Preview-Identity": "other-owner"}).status == 404
            check_public_runs(browser, page, url, saved_name, saved_url, phase_order)
            check_hosted_archive_limit(context, url, context.request.get(saved_url).json()["archive"], maximum_episodes)
        sort.select_option("newest")
        page.get_by_role("row").filter(has_text=saved_name).get_by_role("button", name="Review").click()
        expect(page.locator("#detail-name")).to_have_text(saved_name)
        page.once("dialog", lambda dialog: dialog.dismiss())
        page.locator("#delete-run").click()
        assert context.request.get(saved_url).status == 200
        page.once("dialog", lambda dialog: dialog.accept())
        page.locator("#delete-run").click()
        expect(page.get_by_role("row").filter(has_text=saved_name)).to_have_count(0)
        expect(sort).to_have_value("newest")
        assert context.request.get(saved_url).status == 404
        page.goto(f"{url}/train/?reproduce={saved_id}")
        expect(page.locator("#study-config-status")).to_contain_text("Could not load the saved run.", timeout=25000)
        assert len(context.request.get(f"{url}/api/runs").json()["runs"]) == len(records) - 1
    finally:
        context.close()


def check_grid_playback(page):
    page.clock.install()
    choose_setting(page, "algorithm", "dqn")
    page.locator("#configure").click()
    page.locator("#episodes").fill("115")
    page.locator("#close-config").click()
    page.evaluate("""
        () => {
            const send = window.request;
            window.request = async (path, body) => {
                if (path === "advance" && body.cursor === 0) {
                    await new Promise(resolve => { window.releaseFirstBatch = resolve; });
                }
                if (path === "advance" && body.cursor === 100) {
                    await new Promise(resolve => { window.releaseTraining = resolve; });
                }
                return send(path, body);
            };
        }
    """)
    curve = page.locator("#curve-panel")
    curve_status = curve.locator("#curve-status")
    chart = curve.locator("#chart")
    page.locator("#start").click()
    page.wait_for_function("typeof window.releaseFirstBatch === 'function'", timeout=30000)
    expect(curve_status).to_have_text("Training · 0 / 115 episodes")
    expect(chart).to_be_hidden()
    expect(page.locator("#run-archive")).to_be_hidden()
    expect(page.locator("#monitor-table")).to_be_hidden()
    expect(page.locator("#monitor-status")).to_have_text("Trained 0 of 115 episodes")
    expect(page.locator("#monitor-setup-link")).to_be_hidden()
    expect(page.locator("#monitor-progress")).to_be_hidden()
    page.evaluate("window.releaseFirstBatch()")
    expect(chart).to_be_visible()
    expect(curve_status).to_have_text("Training · 100 / 115 episodes", timeout=15000)
    expect(chart).to_have_attribute("aria-label", re.compile(r"Returns for 100 training episodes"))
    page.wait_for_function("typeof window.releaseTraining === 'function'", timeout=30000)
    maps = page.locator(".floor-panel #route-map-group")
    cards = maps.locator(".monitor-card:not([hidden])")
    episodes = [f"Episode {number}" for number in range(20, 101, 10)]
    expect(cards.locator(".monitor-episode")).to_have_text(episodes)
    expect(page.locator("#route-map-title")).to_be_visible()
    expect(page.locator("#map")).to_be_hidden()
    table = page.locator("#monitor-table")
    expect(table).to_be_visible()
    training_height = table.bounding_box()["height"]
    rows = table.locator("tbody tr")
    expect(rows).to_have_count(100)
    expect(rows.first.locator("th")).to_have_text("Episode 1")
    expect(rows.last.locator("th")).to_have_text("Episode 100")
    assert table.evaluate("element => element.scrollHeight - element.clientHeight - element.scrollTop <= 2")
    table.evaluate("element => element.scrollTop = 0")
    jump = page.locator("#monitor-latest")
    expect(jump).to_be_visible()
    assert len({card["y"] for card in (tile.bounding_box() for tile in cards.all())}) == 3

    trace = page.locator("#trace-title")
    view_toggle = page.locator("#monitor-view")
    expect(view_toggle).to_have_text("Latest episode")
    view_toggle.click()
    expect(trace).to_contain_text("Training episode 100")
    expect(page.locator("#play")).to_have_text("Pause trace")
    expect(page.locator("#cumulative-reward")).not_to_have_text("0")
    page.locator("#scrub").press("Home")
    view_toggle.click()
    expect(maps).to_be_visible()
    progress = page.locator("#monitor-progress")
    progress.scroll_into_view_if_needed()
    duration = page.evaluate("Math.ceil(episodeGrid.group.duration)")
    page.clock.fast_forward(duration + 250)
    page.clock.run_for(64)
    before = progress.evaluate("element => element.value")
    page.clock.run_for(80)
    after = progress.evaluate("element => element.value")
    assert 0 < before < after < 1, f"Grid stalled during a delayed DQN batch: {before:.3f} → {after:.3f}"
    expect(page.locator("#route-map-status")).to_contain_text("Trained 100 of 115 episodes")

    control = page.locator("#monitor-play")
    control.click()
    expect(control).to_have_text("Follow training")
    grid_paused = progress.get_attribute("value")
    page.clock.run_for(128)
    expect(progress).to_have_attribute("value", grid_paused)
    control.click()
    expect(control).to_have_text("Pause grid")

    training_control = page.locator("#pause")
    training_control.click()
    expect(curve_status).to_have_text("Paused · 100 / 115 episodes")
    curve.locator("summary").click()
    progress.scroll_into_view_if_needed()
    expect(page.locator("#route-map-status")).to_contain_text("Training paused")
    training_paused = progress.get_attribute("value")
    page.evaluate("window.releaseTraining()")
    expect(page.locator("#route-map-status")).to_have_text("Trained 110 of 115 episodes · Training paused")
    expect(curve_status).to_have_text("Paused · 110 / 115 episodes")
    expect(rows).to_have_count(110)
    assert table.evaluate("element => element.scrollTop") == 0
    expect(chart).to_be_hidden()
    open_details(page, "#curve-panel")
    expect(chart).to_be_visible()
    page.clock.run_for(128)
    expect(progress).to_have_attribute("value", training_paused)

    selected = maps.get_by_role("button", name=re.compile(r"^Replay Episode 20,"))
    selected.press("Enter")
    expect(maps).to_be_hidden()
    expect(page.locator("#floor-heading")).to_be_focused()
    expect(page.locator("#play")).to_be_visible()
    expect(page.locator("#scrub")).to_be_visible()
    training_control.click()
    expect(page.locator("#status")).to_have_text("Complete", timeout=10000)
    expect(curve_status).to_have_text("Complete · 115 / 115 episodes")
    expect(page.locator("#run-archive")).to_be_visible()
    completed_height = table.bounding_box()["height"]
    assert completed_height >= 200 and abs(completed_height - training_height) <= 1, (
        f"Episode history shrank from {training_height}px to {completed_height}px after training"
    )
    expect(chart).to_be_visible()
    expect(chart).to_have_attribute("aria-label", re.compile(r"Returns for 115 training episodes"))
    expect(trace).to_contain_text("Training episode 20 ·")
    expect(view_toggle).to_have_text("Back to route maps")
    view_toggle.press("Enter")
    expect(selected).to_be_focused()
    page.emulate_media(reduced_motion="reduce")
    expect(page.locator("#route-map-status")).to_contain_text("Showing final positions")
    expect(selected).to_be_focused()
    expect(cards.locator(".monitor-episode")).to_have_text(episodes)
    expect(page.locator("#monitor-range")).to_have_text("Episodes 1–115")
    expect(rows.locator("th")).to_have_text([f"Episode {number}" for number in range(1, 116)])
    assert table.evaluate("element => element.scrollTop") == 0
    jump.click()
    expect(jump).to_be_hidden()
    expect(table).to_be_focused()
    assert table.evaluate("element => element.scrollHeight - element.clientHeight - element.scrollTop <= 2")
    expect(control).to_have_text("Show latest group")
    expect(control).to_be_enabled()
    control.click()
    expect(cards.locator(".monitor-episode")).to_have_text([*episodes[2:], "Episode 110", "Episode 115"])
    expect(table.locator(".monitor-row-button")).to_have_text([*episodes[2:], "Episode 110", "Episode 115"])
    expect(rows).to_have_count(115)
    expect(progress).to_have_attribute("value", "1")
    page.emulate_media(reduced_motion="no-preference")
    expect(control).to_have_text("Pause grid")
    page.clock.run_for(page.evaluate("Math.ceil(episodeGrid.group.duration)") + 64)
    expect(progress).to_have_attribute("value", "1", timeout=10000)
    expect(control).to_have_text("Replay group")


def exported_episodes(page):
    with page.expect_download() as downloaded:
        page.locator("#export").click()
    with downloaded.value.path().open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_stocked_racks(page):
    choose_setting(page, "environment", "stocked_racks")
    expect(page.locator("#algorithm")).to_have_value("q_learning")
    expect(page.locator("#algorithm")).to_be_enabled()

    page.locator("#start").click()
    expect(page.locator("#status")).to_have_text("Complete")
    check_policy_replay(page)
    expect(page.locator("#policy-evaluation")).to_contain_text("2 across stocked-rack orders")
    page.locator("#reference").click()
    expect(page.locator("#trace-limit")).to_have_text("0 / 14")
    expect(page.locator("#order-status")).to_contain_text("Tote empty")
    item = "CARTON" if "Order CARTON" in page.locator("#order-status").inner_text() else "REFILL"
    pickup_tick, bay = (5, "A") if item == "CARTON" else (10, "B")
    page.locator("#scrub").fill(str(pickup_tick))
    expect(page.locator("#event .event-chip")).to_have_text(["Wait", f"Picked up {item}"])
    expect(page.locator("#order-status")).to_contain_text(f"Tote {item}")
    expect(page.locator("#order-status")).to_contain_text(f"{bay} {item} ×0")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("0")
    page.locator("#scrub").fill("14")
    expect(page.locator("#event")).to_contain_text("Delivered")
    expect(page.locator("#order-status")).to_contain_text("Tote empty")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("+100")

    records = exported_episodes(page)
    assert {record["order"] for record in records} == {"CARTON", "REFILL"}
    assert {record["environment"] for record in records} == {"stocked_racks"}
    assert all(record["pickup_tick"] for record in records if record["outcome"] == "delivered")

    choose_setting(page, "environment", "navigation")
    expect(page.locator("#mission")).to_have_count(0)
    expect(page.locator("#environment-note")).to_have_text("Deliver the loaded parcel to the dock within 100 ticks.")


def check_charging_dock(page):
    choose_setting(page, "environment", "charging_dock")
    page.locator("#configure").click()
    expect(page.locator("#battery-protocol")).to_have_value("full")
    expect(page.locator("#warm-start")).to_have_count(0)
    page.locator("#close-config").click()
    preview_warehouse(page)
    expect(page.locator("#trace-limit")).to_have_text("0 / 14")
    expect(page.locator("#battery-status")).to_have_text("Battery 50 / 50 units (100%) · Charging ticks 0")
    choose_setting(page, "battery-protocol", "low")
    expect(page.locator("#trace-limit")).to_have_text("0 / 16")
    expect(page.locator("#battery-status")).to_have_text("Battery 12 / 50 units (24%) · Charging ticks 0")
    page.locator("#scrub").fill("2")
    expect(page.locator("#event .event-chip")).to_have_text(["Wait", "Charged +1"])
    expect(page.locator("#battery-status")).to_have_text("Battery 14 / 50 units (28%) · Charging ticks 2")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("0")
    page.locator("#scrub").fill("16")
    expect(page.locator("#battery-status")).to_have_text("Battery 0.8 / 50 units (2%) · Charging ticks 2")
    expect(page.locator("#event")).to_contain_text("Delivered")
    choose_setting(page, "battery-protocol", "full")
    expect(page.locator("#trace-limit")).to_have_text("0 / 14")
    page.locator("#scrub").fill("1")
    expect(page.locator("#battery-status")).to_have_text("Battery 49 / 50 units (98%) · Charging ticks 0")
    page.locator("#start").click()
    expect(page.locator("#status")).to_have_text("Complete")
    expect(page.locator("#progress")).to_have_attribute("value", "25")
    check_policy_replay(page)
    expect(page.locator("#policy-evaluation")).to_contain_text("2 across orders with full-charge starts")
    expect(page.locator("#policy-evaluation")).to_contain_text("Battery depletions")
    page.locator("#reference").click()
    expect(page.locator("#trace-limit")).to_have_text("0 / 14")
    records = exported_episodes(page)
    assert len(records) == 25
    assert {record["battery_case"] for record in records} == {"full"}
    assert {record["training_protocol"] for record in records} == {"scratch"}
    assert "pretraining_episodes" not in records[0]
    assert "warm_start" not in records[0]
    assert all(record["end_charge"] and record["charge_ticks"] for record in records)


def check_pack_and_stage(page):
    choose_setting(page, "environment", "pack_and_stage")
    preview_warehouse(page)
    expect(page.locator("#battery-status")).to_have_text("Battery 50 / 50 units (100%) · Charging ticks 0")
    expect(page.locator("#trace-limit")).to_have_text("0 / 17")
    expect(page.locator("#map")).to_have_attribute(
        "aria-label", re.compile(r"Packing station at column H, row 6\. Outbound staging at column I, row 6\."),
    )
    page.locator("#scrub").fill("14")
    expect(page.locator("#order-status")).to_contain_text("Tote CARTON")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("0")
    page.locator("#scrub").fill("16")
    expect(page.locator("#event .event-chip")).to_have_text(["Wait", "Packed CARTON"])
    expect(page.locator("#order-status")).to_contain_text("Carton CARTON packed")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("0")
    page.locator("#scrub").fill("17")
    expect(page.locator("#event")).to_contain_text("Staged for shipment")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("+100")
    choose_setting(page, "battery-protocol", "low")
    expect(page.locator("#trace-limit")).to_have_text("0 / 21")
    choose_setting(page, "battery-protocol", "full")
    page.locator("#start").click()
    expect(page.locator("#status")).to_have_text("Complete")
    expect(page.locator("#progress")).to_have_attribute("value", "25")
    check_policy_replay(page)
    expect(page.locator("#policy-evaluation")).to_contain_text("2 across orders with full-charge starts")
    page.locator("#reference").click()
    expect(page.locator("#trace-limit")).to_have_text("0 / 17")
    records = exported_episodes(page)
    assert {record["training_protocol"] for record in records} == {"scratch"}
    assert {record["environment"] for record in records} == {"pack_and_stage"}
    assert {record["initial_charge"] for record in records} == {"50"}
    assert all("pack_tick" in record for record in records)


def check_multiple_layouts(page):
    choose_setting(page, "environment", "multiple_layouts")
    expect(page.locator("#algorithm")).to_have_value("dqn")
    preview_warehouse(page)
    page.locator("#preview-floor").select_option("parallel")
    expect(page.locator("#trace-title")).to_contain_text("Parallel aisles")
    expect(page.locator("#trace-limit")).to_have_text("0 / 16")
    page.locator("#preview-floor").select_option("cross_aisle")
    expect(page.locator("#trace-limit")).to_have_text("0 / 15")
    expect(page.locator("#map")).to_have_attribute(
        "aria-label", re.compile(r"Offset cross-aisle floor\. Tick 0\. Robot at column B, row 7\."),
    )
    page.locator("#scrub").fill("15")
    expect(page.locator("#event")).to_contain_text("Staged for shipment")

    choose_setting(page, "layout-training", "mixed")
    page.locator("#start").click()
    expect(page.locator("#status")).to_have_text("Complete")
    original_card = page.get_by_role("button", name=re.compile(r"^Replay Episode 10, .*Original$"), include_hidden=True)
    parallel_card = page.get_by_role("button", name=re.compile(r"^Replay Episode 25, .*Parallel aisles$"), include_hidden=True)
    for card, floor in ((original_card, "Original"), (parallel_card, "Parallel aisles")):
        card.click()
        expect(page.locator("#trace-title")).to_contain_text(floor)
        expect(page.locator("#map")).to_have_attribute("aria-label", re.compile(rf"^{floor} floor\."))
        assert canvas_pixel(card.locator("canvas"), 55, 55) == canvas_pixel(page.locator("#map"), 55, 55)
        page.get_by_role("button", name="Back to route maps").click()
    assert canvas_pixel(original_card.locator("canvas"), 172, 128) != canvas_pixel(parallel_card.locator("canvas"), 172, 128)

    records = exported_episodes(page)
    assert {record["layout"] for record in records} == {"original", "parallel"}
    assert {record["layout_training"] for record in records} == {"mixed"}
    expect(page.locator("#evaluation-floor")).to_have_value("cross_aisle")
    check_policy_replay(page)
    expect(page.locator("#policy-evaluation")).to_contain_text("Offset cross-aisle (unseen in training)")
    expect(page.locator("#policy-evaluation")).to_contain_text("2 across orders with full-charge starts")
    scenario = "Offset cross-aisle · refill order · full starting charge"
    expect(page.locator("#trace-title")).to_contain_text(scenario)
    policy_title = page.locator("#trace-title").inner_text()
    page.locator("#reference").click()
    expect(page.locator("#trace-title")).to_contain_text(f"Fastest route · {scenario}")
    expect(page.locator("#trace-limit")).to_have_text("0 / 17")
    page.get_by_role("button", name="Back to policy replay").click()
    expect(page.locator("#floor-heading")).to_have_text("Trained policy replay")
    expect(page.locator("#trace-title")).to_have_text(policy_title)
    choose_setting(page, "evaluation-floor", "parallel")
    expect(page.locator("#reference")).to_be_hidden()
    check_policy_replay(page)
    expect(page.locator("#policy-evaluation")).to_contain_text("Parallel aisles (seen in training)")
    assert exported_episodes(page) == records

    choose_setting(page, "layout-training", "original")
    page.locator("#start").click()
    expect(page.locator("#status")).to_have_text("Complete")
    records = exported_episodes(page)
    assert {record["layout"] for record in records} == {"original"}
    assert {record["layout_training"] for record in records} == {"original"}
    check_policy_replay(page)
    expect(page.locator("#policy-evaluation")).to_contain_text("Parallel aisles (unseen in training)")


def check_shared_aisles(page):
    choose_setting(page, "environment", "shared_aisles")
    expect(page.locator("#algorithm")).to_have_value("dqn")
    expect(page.locator("#layout-training-setting")).to_be_hidden()
    preview_warehouse(page)
    open_details(page, ".floor-legend")
    expect(page.locator("#scripted-robot-key")).to_be_visible()
    expect(page.locator("#map")).to_have_attribute(
        "aria-label", re.compile(r"Robot at column B, row 6\. Replenishment AMR at column E, row 5\."),
    )
    preview = page.locator("#aisle-preview")
    for scenario, tick, messages, tally in (
        ("same_cell", "8", ["Same-cell request", "Order AMR denied"], "Denials 1 order / 0 replenishment · Stall ticks 0"),
        ("swap", "9", ["Head-on swap prevented", "Order AMR denied", "Replenishment AMR denied"],
         "Denials 1 order / 1 replenishment · Stall ticks 1"),
        ("occupied", "9", ["Aisle cell occupied", "Replenishment AMR denied"],
         "Denials 0 order / 1 replenishment · Stall ticks 1"),
    ):
        preview.select_option(scenario)
        expect(page.locator("#charge-preview-setting")).to_be_hidden()
        page.locator("#scrub").fill(tick)
        expect(page.locator("#event .event-chip")).to_contain_text(messages)
        expect(page.locator("#aisle-status")).to_contain_text(tally)
        expect(page.locator('[data-term="Delivery"]')).to_have_text("0")
    page.locator("#scrub").fill("10")
    expect(page.locator("#map")).to_have_attribute(
        "aria-label", re.compile(r"Robot at column G, row 6\. Replenishment AMR at column F, row 6\."),
    )
    preview.select_option("carton")
    expect(page.locator("#charge-preview-setting")).to_be_visible()
    page.locator("#scrub").fill("14")
    expect(page.locator("#event")).to_contain_text("Bay replenished")
    page.locator("#scrub").fill("17")
    expect(page.locator("#aisle-status")).to_contain_text("Parked")

    page.locator("#start").click()
    expect(page.locator("#status")).to_have_text("Complete")
    open_details(page, "#latest-episode")
    expect(page.locator("#stall-metric")).to_be_visible()
    page.get_by_role("button", name=re.compile(r"^Inspect Episode 25,")).click()
    open_details(page, "#trace-details")
    expect(page.locator("#aisle-status")).to_be_visible()
    check_policy_replay(page)
    expect(page.locator("#policy-evaluation")).to_contain_text("4 across orders, full-charge starts, and release times")
    expect(page.locator("#policy-evaluation")).to_contain_text("Replenishment AMR parked")
    page.locator("#reference").click()
    expect(page.locator("#trace-limit")).to_have_text("0 / 17")
    page.locator("#scrub").fill("17")
    expect(page.locator("#event")).to_contain_text("Staged for shipment")
    expect(page.locator("#aisle-status")).to_contain_text("Parked")
    records = exported_episodes(page)
    assert {record["release_tick"] for record in records} == {"7", "10"}
    assert {record["environment"] for record in records} == {"shared_aisles"}
    assert any(int(record["stall_ticks"]) > 0 for record in records)
    assert all(record["primary_denials"] and record["scripted_denials"] for record in records)
    choose_setting(page, "environment", "navigation")
    preview_warehouse(page)
    expect(page.locator("#aisle-preview-setting")).to_be_hidden()
    expect(page.locator("#scripted-robot-key")).to_be_hidden()


def check_two_learning_robots(page):
    choose_setting(page, "environment", "two_learning_robots")
    preview_warehouse(page)
    open_details(page, ".floor-legend")
    expect(page.locator("#algorithm")).to_have_value("q_learning")
    assert page.locator("#algorithm option").evaluate_all("options => options.map(option => option.value)") == ALGORITHMS
    expect(page.locator("#hyperparameter-alpha")).to_have_value("0.25")
    expect(page.locator("#second-robot-key")).to_be_visible()
    expect(page.locator("#fleet-first-status")).to_contain_text("AMR 1 · CARTON")
    expect(page.locator("#fleet-second-status")).to_contain_text("AMR 2 · REFILL")
    page.locator("#scrub").fill("15")
    expect(page.locator("#fleet-second-status")).to_contain_text("Order staged")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("+50")
    page.locator("#scrub").fill("16")
    expect(page.locator("#fleet-second-status")).to_contain_text("Exited through staging")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("0")
    page.locator("#scrub").fill("17")
    expect(page.locator("#event")).to_contain_text("Both orders staged")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("+50")

    for algorithm in ALGORITHMS:
        choose_setting(page, "algorithm", algorithm)
        page.locator("#start").click()
        expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
        open_details(page, "#latest-episode")
        expect(page.locator("#fleet-waits-metric")).to_be_visible()
        page.get_by_role("button", name=re.compile(r"^Inspect Episode 25,")).click()
        open_details(page, "#trace-details")
        expect(page.locator("#fleet-second-status")).to_be_visible()
        records = exported_episodes(page)
        assert {record["algorithm"] for record in records} == {algorithm}
        assert {record["weight_delivery_reward"] for record in records} == {"50"}
        assert bool(records[0]["epsilon"]) == (algorithm in ("q_learning", "sarsa", "dqn"))
        assert {record["second_order"] for record in records} == {"CARTON", "REFILL"}
        assert all(record["first_denials"] and record["second_waits"] for record in records)
        choose_setting(page, "fleet-case", "1")
        choose_setting(page, "fleet-policy-mode", "greedy")
        check_policy_replay(page)
        expect(page.locator("#policy-evaluation")).to_contain_text("/2 trials")
        page.locator("#reference").click()
        expect(page.locator("#trace-title")).to_contain_text("Fastest joint route")
        expect(page.locator("#trace-limit")).to_have_text("0 / 21")
        expect(page.locator("#fleet-first-status")).to_contain_text("AMR 1 · REFILL")
        choose_setting(page, "fleet-policy-mode", "sampled")
        expect(page.locator("#reference")).to_be_hidden()
        check_policy_replay(page)
        expect(page.locator("#policy-evaluation")).to_contain_text("/8 trials")
        assert exported_episodes(page) == records
    page.locator("#evaluate-tuning").click()
    expect(page.locator("#tuning-status")).to_contain_text("Baseline saved", timeout=15000)
    page.locator("#configure").click()
    open_details(page, "#advanced-settings")
    page.locator("#hyperparameter-rollout_episodes").fill("5")
    page.locator("#close-config").click()
    page.locator("#start").click()
    expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
    page.locator("#evaluate-tuning").click()
    expect(page.locator("#tuning-changes")).to_contain_text("Episodes per update 10 to 5", timeout=15000)
    assert {record["rollout_episodes"] for record in exported_episodes(page)} == {"5"}
    page.locator("#clear-tuning").click()
    expect(page.locator("#evaluate-tuning")).to_have_text("Save as baseline")
    page.locator("#configure").click()
    open_details(page, "#advanced-settings")
    page.locator("#reset-hyperparameters").click()
    page.locator("#close-config").click()
    choose_setting(page, "environment", "navigation")
    preview_warehouse(page)
    expect(page.locator("#algorithm")).to_have_value("q_learning")
    expect(page.locator("#second-robot-key")).to_be_hidden()


def check_continuous_fulfillment(page):
    choose_setting(page, "environment", "continuous_fulfillment")
    preview_warehouse(page)
    expect(page.locator("#trace-title")).to_contain_text("burst workload")
    expect(page.locator("#trace-limit")).to_have_text("0 / 80")
    expect(page.locator("#shift-stock")).to_contain_text("CARTON 1 (1 reserved)")
    page.locator("#scrub").fill("14")
    expect(page.locator("#shift-packing")).to_contain_text("FIFO queue #1, #2")
    page.locator("#scrub").fill("15")
    expect(page.locator("#shift-packing")).to_contain_text("Packing #1 · 3 ticks left · FIFO queue #2")
    page.locator("#scrub").fill("18")
    expect(page.locator("#shift-packing")).to_contain_text("Packing idle · FIFO queue #2")
    page.locator("#scrub").fill("19")
    expect(page.locator("#shift-packing")).to_contain_text("Packing #2 · 3 ticks left")
    expect(page.locator('[data-term="Delivery"]')).to_have_text("+50")
    page.locator("#scrub").fill("80")
    expect(page.locator("#shift-orders")).to_contain_text("Released 12 · Staged 4 · Backlog 8")
    page.get_by_text("Released orders", exact=True).click()
    expect(page.locator("#shift-order-list li")).to_have_count(12)
    expect(page.locator("#shift-order-list li").last).to_contain_text("Awaiting assignment")

    expect(page.locator("#algorithm")).to_have_value("q_learning")
    assert page.locator("#algorithm option").evaluate_all("options => options.map(option => option.value)") == ALGORITHMS
    choose_setting(page, "algorithm", "ppo")
    page.locator("#start").click()
    expect(page.locator("#status")).to_have_text("Complete", timeout=20000)
    open_details(page, "#latest-episode")
    expect(page.locator("#shift-throughput-metric")).to_be_visible()
    expect(page.locator("#completion-label")).to_have_text("Orders staged")
    records = exported_episodes(page)
    assert {record["workload"] for record in records} == {"paced", "burst"}
    assert {record["weight_failure_cost"] for record in records} == {"50"}
    assert {record["weight_blocked_cost"] for record in records} == {"0"}
    assert all(int(row["released"]) == int(row["backlog"]) + int(row["orders_completed"]) for row in records)
    expect(page.locator("#fleet-case")).to_have_value("2")
    check_policy_replay(page)
    expect(page.locator("#policy-evaluation")).to_contain_text("Burst workload · 8 trials")
    expect(page.locator("#policy-evaluation")).to_contain_text("Dispatch reference staged 4/12")
    page.locator("#reference").click()
    expect(page.locator("#trace-title")).to_contain_text("Centralized dispatch reference")
    choose_setting(page, "fleet-case", "0")
    choose_setting(page, "fleet-policy-mode", "greedy")
    check_policy_replay(page)
    expect(page.locator("#policy-evaluation")).to_contain_text("Paced workload · 2 trials")
    expect(page.locator("#policy-evaluation")).to_contain_text("Dispatch reference staged 4/6")
    assert exported_episodes(page) == records
    choose_setting(page, "environment", "navigation")
    preview_warehouse(page)
    expect(page.locator("#shift-panel")).to_be_hidden()


def check_single_robot_algorithms(page):
    algorithm = page.locator("#algorithm")
    for phase, method in (
        ("stocked_racks", "ppo"),
        ("charging_dock", "dqn"),
        ("pack_and_stage", "sarsa"),
        ("multiple_layouts", "q_learning"),
        ("shared_aisles", "sarsa"),
    ):
        choose_setting(page, "environment", phase)
        expect(algorithm).to_be_enabled()
        assert algorithm.locator("optgroup:not([disabled]) option").evaluate_all(
            "options => options.map(option => option.value)"
        ) == ALGORITHMS
        choose_setting(page, "algorithm", method)
        if phase == "multiple_layouts":
            choose_setting(page, "layout-training", "mixed")
        page.locator("#start").click()
        expect(page.locator("#status")).to_have_text("Complete")
        check_policy_replay(page)
        expect(page.locator("#policy-evaluation")).to_be_visible()
        records = exported_episodes(page)
        assert {record["algorithm"] for record in records} == {method}
        assert len(records) == 25
        assert {record["training_protocol"] for record in records} == {"scratch"}
        if phase == "multiple_layouts":
            assert {record["layout"] for record in records} == {"original", "parallel"}
    choose_setting(page, "environment", "stocked_racks")
    expect(algorithm).to_have_value("ppo")
    choose_setting(page, "environment", "navigation")
    expect(algorithm).to_have_value("q_learning")


def check_browser(url, channel, hosted=False):
    train_url = f"{url}/train/"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=channel)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 720}, reduced_motion="reduce")
            page.set_default_timeout(5000)
            errors = []

            def record_response(response):
                required_resources = {"document", "script", "stylesheet", "fetch", "xhr"}
                if response.status >= 400 and response.request.resource_type in required_resources:
                    errors.append(f"HTTP {response.status} from {response.url}")

            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("response", record_response)
            try:
                page.goto(f"{train_url}#episode-grid")
                expect(page.locator("#status")).to_have_text("Ready", timeout=25000)
                expect(page.locator("#run-archive")).to_be_hidden()
                expect(page.locator("#floor-heading")).to_have_text("Warehouse map")
                expect(page.locator("#map")).to_be_in_viewport(ratio=1)
                expect(page.locator("#play")).to_be_in_viewport(ratio=1)
                expect(page.locator("#trace-limit")).to_have_text("0 / 7")
                floor = page.locator(".floor").bounding_box()
                inspector = page.locator(".floor-inspector").bounding_box()
                assert floor and inspector, "Expected the warehouse floor and transition inspector"
                assert inspector["y"] >= floor["y"] + floor["height"], "Expected the inspector below the warehouse floor"
                legend = page.locator(".floor-legend")
                map_key = legend.locator("summary")
                expect(map_key).to_be_visible()
                expect(legend.locator("ul")).to_be_hidden()
                map_key.press("Enter")
                expect(legend.locator("ul")).to_be_visible()
                map_key.press("Space")
                expect(legend.locator("ul")).to_be_hidden()
                check_map_styles(page)
                expect(page.locator("#monitor-play")).to_be_hidden()
                expect(page.locator("#monitor-status")).to_have_text("No episodes recorded yet.")
                scrubber = page.get_by_role("slider", name="Trace tick")
                cumulative = page.locator("#cumulative-reward")
                expect(cumulative).to_have_text("0")
                scrubber.fill("2")
                expect(page.locator("#step-reward")).to_have_text("-0.25")
                expect(cumulative).to_have_text("-0.5")
                scrubber.press("ArrowLeft")
                expect(cumulative).to_have_text("-0.25")
                scrubber.press("Home")
                expect(cumulative).to_have_text("0")
                scrubber.press("End")
                expect(page.locator("#event")).to_contain_text("Delivered")
                expect(page.locator("#map")).to_have_attribute("aria-label", re.compile(r"Parcel at the dock"))
                open_details(page, "#trace-details")
                expect(page.locator("#reward-terms [data-term='Delivery']")).to_have_text("+100")
                page.locator("#configure").scroll_into_view_if_needed()
                bounds = page.locator("#map").bounding_box()
                page.locator("#configure").click()
                config = page.get_by_role("dialog", name="Run configuration")
                expect(config).to_be_visible()
                expect(config.locator("#traffic, #exposure, #profile")).to_have_count(0)
                expect(page.locator("#run-heading")).to_be_focused()
                anchor = page.locator("#configure").bounding_box()
                panel = config.bounding_box()
                assert abs(anchor["x"] + anchor["width"] - panel["x"] - panel["width"]) < 2
                assert page.locator("#map").bounding_box() == bounds
                page.keyboard.press("Escape")
                expect(page.locator("#configure")).to_be_focused()
                expect(scrubber).to_have_value(scrubber.get_attribute("max"))
                page.locator("#monitor-setup-link").press("Enter")
                expect(page.locator("#run-heading")).to_be_focused()
                page.locator("#episodes").fill("1")
                page.locator("#close-config").click()
                page.locator("#start").click()
                expect(config).to_be_visible()
                expect(page.locator("#episodes")).to_be_focused()
                page.locator("#episodes").fill("25")
                page.locator("#close-config").click()
                expect(page.locator('#algorithm optgroup[label="Hybrid"] option[value="ppo"]')).to_have_count(1)
                selected = page.get_by_role("button", name=re.compile(r"^Inspect Episode 10,"))
                for algorithm in ("q_learning", "ppo"):
                    choose_setting(page, "algorithm", algorithm)
                    page.locator("#start").click()
                    expect(page.locator("#status")).to_have_text("Complete")
                    expect(page.locator("#progress")).to_have_attribute("value", "25")
                    expect(page.locator("#monitor-range")).to_have_text("Episodes 1–25")
                    expect(page.locator("#monitor-rows tr")).to_have_count(25)
                    expect(page.locator(".monitor-row-button")).to_have_text(["Episode 10", "Episode 20", "Episode 25"])
                    expect(page.locator(".floor-panel #monitor-cards")).to_be_visible()
                    warehouse, outcome, curve, table = [
                        page.locator(selector).bounding_box() for selector in
                        ("#monitor-cards", "#outcomes-heading", "#curve-heading", "#monitor-table")
                    ]
                    assert outcome["y"] < curve["y"] < table["y"]
                    assert warehouse["x"] + warehouse["width"] < table["x"]
                    page.get_by_role("button", name="Latest episode").click()
                    expect(page.locator("#trace-title")).to_contain_text("Training episode 25 ·")
                    expect(page.locator("#play")).to_have_text("Play trace")
                    page.evaluate("window.originalMap = document.querySelector('#map')")
                    row = page.locator("#monitor-rows tr").nth(9)
                    expect(row.locator(".monitor-outcome")).to_have_text(re.compile(r"\S"))
                    for metric in ("return", "steps"):
                        expect(row.locator(f"[data-metric='{metric}']")).to_have_text(re.compile(r"\d"))
                    reward = row.locator("[data-metric='return']").inner_text()
                    selected.press("Enter")
                    expect(selected).to_have_attribute("aria-pressed", "true")
                    expect(selected).to_be_focused()
                    expect(page.locator("#trace-title")).to_contain_text("Training episode 10")
                    assert page.evaluate("window.originalMap === document.querySelector('#map')")
                    expect(page.locator("#curve-selection")).to_have_text(f"Episode 10 · Return {reward}")
                    expect(page.locator("#map")).to_be_in_viewport(ratio=1)
                    expect(scrubber).to_be_in_viewport(ratio=1)
                    expect(cumulative).to_have_text("0")
                    open_details(page, "#curve-panel")
                    expect(page.locator("#chart-figure")).to_be_visible()
                    page.locator("#jump-to-outcome").press("Enter")
                    expect(scrubber).to_have_value(scrubber.get_attribute("max"))
                    expect(cumulative).to_have_text(reward)
                    expect(page.locator("#jump-outcome-status")).to_have_text(re.compile(r".+ at tick \d+\."))
                    check_policy_replay(page)
                    expect(cumulative).to_have_text("0")
                    expect(page.locator("#curve-selection")).to_be_hidden()
                    expect(page.locator("#policy-evaluation")).to_contain_text("1 across the static floor")
                    expect(selected).to_have_attribute("aria-pressed", "false")
                    page.locator("#reference").click()
                    expect(page.locator("#trace-title")).to_contain_text("Fastest route · static floor")
                    expect(page.locator("#trace-limit")).to_have_text("0 / 7")
                    records = exported_episodes(page)
                    assert not {"profile", "traffic", "phase", "exposures", "exposure_cost", "reward_exposure"} & records[0].keys()
                    assert {record["weight_delivery_reward"] for record in records} == {"100"}
                    assert {record["weight_time_cost"] for record in records} == {"0.2"}
                    expect(page.locator("#error")).to_be_hidden()
                map_key.click()
                expect(page.locator("#map-key-reference")).to_be_visible()
                map_key.click()
                page.locator("#map").scroll_into_view_if_needed()
                page.set_viewport_size({"width": 390, "height": 740})
                expect(page.locator("#map")).to_be_in_viewport(ratio=1)
                expect(page.locator("#open-episodes")).to_be_in_viewport(ratio=0.95)
                page.locator("#configure").click()
                expect(config).to_be_visible()
                mobile_config = config.bounding_box()
                assert abs(mobile_config["y"] + mobile_config["height"] - 740) < 2
                page.keyboard.press("Escape")
                expect(page.locator("#configure")).to_be_focused()
                page.locator("#open-episodes").click()
                episode_sheet = page.get_by_role("dialog", name="Episodes")
                expect(episode_sheet.get_by_role("columnheader", name="Return")).to_be_visible()
                selected.click()
                expect(episode_sheet).to_be_hidden()
                expect(page.locator("#floor-heading")).to_be_focused()
                expect(page.locator("#trace-title")).to_contain_text("Training episode 10")
                back_to_maps = page.get_by_role("button", name="Back to route maps")
                back_to_maps.click()
                mobile_cards = page.locator(".floor-panel .monitor-card:not([hidden])")
                expect(mobile_cards).to_have_count(3)
                assert mobile_cards.nth(2).bounding_box()["y"] == mobile_cards.first.bounding_box()["y"]
                expect(mobile_cards.first).to_be_focused()
                page.set_viewport_size({"width": 390, "height": 640})
                mobile_cards.nth(1).click()
                expect(page.locator("#floor-heading")).to_be_focused()
                expect(page.locator("#trace-title")).to_contain_text("Training episode 20")
                expect(page.locator("#map")).to_be_in_viewport(ratio=1)
                expect(scrubber).to_be_in_viewport(ratio=1)
                expect(cumulative).to_be_in_viewport(ratio=1)
                page.set_viewport_size({"width": 390, "height": 740})
                page.locator("#open-outcomes").click()
                outcomes_sheet = page.get_by_role("dialog", name="Learning outcomes")
                expect(outcomes_sheet.locator("#curve-status")).to_have_text("Complete · 25 / 25 episodes")
                expect(outcomes_sheet.locator("#chart")).to_be_in_viewport(ratio=1)
                expect(outcomes_sheet.locator("#curve-selection")).to_be_visible()
                page.keyboard.press("Escape")
                expect(page.locator("#open-outcomes")).to_be_focused()
                page.locator("#replay").click()
                expect(page.locator("#floor-heading")).to_have_text("Trained policy replay")
                expect(page.locator("#play")).to_be_in_viewport(ratio=1)
                expect(page.get_by_role("dialog")).to_have_count(0)
                assert page.evaluate("window.originalMap === document.querySelector('#map')")
                page.set_viewport_size({"width": 1280, "height": 720})
                choose_setting(page, "algorithm", "q_learning")
                check_stocked_racks(page)
                check_charging_dock(page)
                check_pack_and_stage(page)
                check_multiple_layouts(page)
                check_shared_aisles(page)
                check_two_learning_robots(page)
                check_continuous_fulfillment(page)
                check_single_robot_algorithms(page)
                provenance = check_reward_weights(page)
                expect(page.locator("#error")).to_be_hidden()
                maximum_episodes = int(page.locator("#episodes").get_attribute("max"))
                choose_setting(page, "environment", "navigation")
                choose_setting(page, "algorithm", "q_learning")
                page.locator("#start").click()
                expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
                second_name = "alpha Q-learning navigation sample"
                second_href = save_training_run(page, second_name)
                choose_setting(page, "algorithm", "dqn")
                page.locator("#start").click()
                expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
                third_name = "DQN navigation sample"
                third_href = save_training_run(page, third_name)
                choose_setting(page, "environment", "continuous_fulfillment")
                choose_setting(page, "algorithm", "ppo")
                page.locator("#configure").click()
                page.locator("#episodes").fill("30")
                page.locator("#start-config").click()
                expect(page.locator("#status")).to_have_text("Complete", timeout=25000)
                original_shift_metrics = tuple(page.locator(f"#{metric}-stat").inner_text() for metric in ("success", "reward"))
                choose_setting(page, "fleet-policy-mode", "sampled")
                open_details(page, "#study-evaluation")
                page.locator("#study-panel").select_option("shift-development")
                page.locator("#evaluate-study").click()
                expect(page.locator("#export-study")).to_be_visible(timeout=25000)
                first_name = "PPO shift sample"
                first_href = save_training_run(page, first_name)
                expect(page.locator("#run-save-status")).to_contain_text(first_name)
                assert save_training_run(page, first_name) == first_href
                assert second_href != first_href
                assert third_href not in (first_href, second_href)
                check_charging_study_import(page, provenance)
                page.context.close()
                check_saved_run_library(browser, url, [
                    (first_name, "Continuous fulfillment", first_href),
                    (second_name, "Navigation", second_href),
                    (third_name, "Navigation", third_href),
                ], hosted, maximum_episodes, original_shift_metrics)
                grid_page = browser.new_page(viewport={"width": 1536, "height": 900}, reduced_motion="no-preference")
                grid_page.set_default_timeout(5000)
                grid_page.on("pageerror", lambda error: errors.append(str(error)))
                grid_page.on("response", record_response)
                grid_page.goto(train_url)
                expect(grid_page.locator("#status")).to_have_text("Ready", timeout=25000)
                check_grid_playback(grid_page)
                grid_page.close()
                preset_page = browser.new_page(reduced_motion="reduce")
                preset_page.set_default_timeout(5000)
                preset_page.on("pageerror", lambda error: errors.append(str(error)))
                preset_page.on("response", record_response)
                check_config_presets(preset_page, train_url)
            finally:
                if errors:
                    raise RuntimeError("\n".join(errors))
        finally:
            browser.close()


def check_server(command, channel, hosted=False):
    with subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        try:
            startup_timeout = Timer(10, server.kill)
            startup_timeout.start()
            try:
                startup = server.stdout.readline().strip()
            finally:
                startup_timeout.cancel()
            url = startup.rpartition(" ")[2]
            if not re.fullmatch(r"http://127\.0\.0\.1:[1-9]\d*", url):
                raise RuntimeError(f"Dashboard failed to start within 10 seconds: {startup or 'no startup output'}")
            check_browser(url, channel, hosted=hosted)
        finally:
            server.terminate()


def check_local(channel):
    check_server([sys.executable, "-B", "app.py", "--port", "0", "--runs-db", ":memory:"], channel)


def check_hosted(channel):
    subprocess.run([sys.executable, "scripts/build_hosted_dashboard.py"], cwd=PROJECT_ROOT, check=True)
    check_server(["node", "scripts/preview_hosted_dashboard.mjs"], channel, hosted=True)


def main():
    parser = argparse.ArgumentParser(description="Start and exercise the dashboard in a fresh browser.")
    parser.add_argument("--channel", help="Use an installed Chromium browser, such as msedge.")
    parser.add_argument("--hosted", action="store_true", help="Build and check the ChatGPT Site assets.")
    options = parser.parse_args()
    check = check_hosted if options.hosted else check_local
    check(options.channel)
    print("Dashboard smoke passed for V0–V7, configuration presets, saved policies, and saved-run reproduction.")


if __name__ == "__main__":
    main()
