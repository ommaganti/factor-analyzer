"""Headless smoke test for the Streamlit app using AppTest.

Runs the app script in-process (no server), exercises the full analysis path
reactively, and fails loudly if anything raises. Run: python smoke_test.py
"""
from streamlit.testing.v1 import AppTest


def main() -> None:
    at = AppTest.from_file("app.py", default_timeout=120)

    # 1) Initial load runs reactively on the default ticker (AAPL) — no button.
    #    at.exception is an ElementList (empty == no exception), never None.
    at.run()
    assert len(at.exception) == 0, f"Exception on initial load: {[e.value for e in at.exception]}"
    titles = [t.value for t in at.title]
    metrics = [(m.label, m.value) for m in at.metric]
    assert any("AAPL" in t for t in titles), f"Expected AAPL in titles, got {titles}"
    assert len(metrics) >= 4, f"Expected 4 metric cards, got {metrics}"
    print("[1/3] default reactive run OK")
    print("  metrics:", metrics)

    # 2) Add peers reactively -> exercises peer-comparison and residual-PCA tabs.
    #    text_input[0] = ticker, text_input[1] = manual peers.
    at.text_input[1].set_value("MSFT NVDA").run()
    assert len(at.exception) == 0, f"Exception with peers: {[e.value for e in at.exception]}"
    print("[2/3] reactive run with peers OK")

    # 3) Empty ticker -> should hit the guard, show the prompt, and stop cleanly.
    at.text_input[0].set_value("").run()
    assert len(at.exception) == 0, f"Exception on empty ticker: {[e.value for e in at.exception]}"
    assert any("Enter a ticker" in i.value for i in at.info), "Expected the empty-ticker prompt"
    print("[3/3] empty-ticker guard OK")

    print("\nSMOKE_TEST_PASSED")


if __name__ == "__main__":
    main()
