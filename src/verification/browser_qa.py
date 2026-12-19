"""Playwright browser QA & screenshot verification for VinoSense AI Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def run_browser_qa(base_url: str, screenshots_dir: Path) -> dict:
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []
    overflow_checks: dict[str, bool] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        # 1. Desktop (1440x900)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on("requestfailed", lambda req: failed_requests.append(f"{req.method} {req.url}"))

        page.goto(base_url, wait_until="networkidle")
        page.wait_for_selector("text=5,320", timeout=10000)
        overflow_checks["desktop_1440"] = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=str(screenshots_dir / "01-overview-desktop.png"), full_page=True)

        # Dataset Explorer
        page.click("text=Dataset Explorer")
        page.wait_for_selector("text=5,320 cleaned records", timeout=10000)
        page.click("text=Red Wine")
        page.wait_for_selector("text=1,359 cleaned records", timeout=10000)
        page.screenshot(path=str(screenshots_dir / "02-dataset-explorer-desktop.png"), full_page=True)

        # Model Performance
        page.click("text=Model Performance")
        page.wait_for_selector("text=Why Tuned Random Forests Were Selected", timeout=10000)
        page.screenshot(path=str(screenshots_dir / "03-model-performance-desktop.png"), full_page=True)

        # Quality Prediction (Red wine)
        page.click("text=Quality Prediction")
        page.click("text=Predict Wine Quality")
        page.wait_for_selector("text=/ 10", timeout=10000)
        red_pred_text = page.locator("text=/ 10").inner_text()
        page.screenshot(path=str(screenshots_dir / "04-quality-prediction-desktop.png"), full_page=True)

        # Feature Insights
        page.click("text=Feature Insights")
        page.wait_for_selector("text=Interpretation Note:", timeout=10000)
        page.screenshot(path=str(screenshots_dir / "05-feature-insights-desktop.png"), full_page=True)

        # About Project
        page.click("text=About Project")
        page.wait_for_selector("text=About VinoSense AI", timeout=10000)
        page.screenshot(path=str(screenshots_dir / "06-about-project-desktop.png"), full_page=True)
        page.close()

        # 2. Tablet (768x1024)
        tablet = browser.new_page(viewport={"width": 768, "height": 1024})
        tablet.goto(base_url, wait_until="networkidle")
        tablet.wait_for_selector("text=5,320", timeout=10000)
        overflow_checks["tablet_768"] = tablet.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        tablet.screenshot(path=str(screenshots_dir / "07-overview-tablet.png"), full_page=True)
        tablet.close()

        # 3. Mobile (390x844)
        mobile = browser.new_page(viewport={"width": 390, "height": 844})
        mobile.goto(base_url, wait_until="networkidle")
        mobile.wait_for_selector("text=5,320", timeout=10000)
        overflow_checks["mobile_390"] = mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        mobile.screenshot(path=str(screenshots_dir / "08-overview-mobile.png"), full_page=True)

        # Open mobile drawer -> Quality Prediction -> White wine
        mobile.click("button[aria-label='Open menu']")
        mobile.click("text=Quality Prediction")
        mobile.click("button:has-text('white')")
        mobile.click("text=Predict Wine Quality")
        mobile.wait_for_selector("text=/ 10", timeout=10000)
        white_pred_text = mobile.locator("text=/ 10").inner_text()
        mobile.screenshot(path=str(screenshots_dir / "09-prediction-mobile.png"), full_page=True)
        mobile.close()

        browser.close()

    return {
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "overflow_checks": overflow_checks,
        "red_prediction": red_pred_text,
        "white_prediction": white_pred_text,
        "screenshots_captured": 9,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_browser_qa("http://localhost:5173", root / "reports" / "dashboard" / "screenshots")
    print(json.dumps(res, indent=2))
