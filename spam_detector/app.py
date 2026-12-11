"""
app.py - Streamlit dashboard

    streamlit run app.py

Tabs:
 1. Live Inbox    - reads Gmail every 30 s and classifies each new email
 2. Check Email   - paste any email text manually
 3. Search Demo   - watch BFS and DFS work step by step
 4. Model Report  - accuracy / precision / recall / confusion matrices
"""

import json
import os

import pandas as pd
import streamlit as st

import cleaning
from detector import SpamDetector
from mail_reader import SPAM_FOLDER, SPAM_LABEL, MailReader

st.set_page_config(page_title="AI Spam Email Detector", page_icon="📧", layout="wide")

if not os.path.exists("models/metrics.json"):
    st.error("Models not found. Run  `python train.py`  first, then restart the app.")
    st.stop()


@st.cache_resource
def get_detector():
    return SpamDetector()


detector = get_detector()
state = st.session_state
state.setdefault("results", {})      # key "folder:uid" -> {email + prediction}
state.setdefault("labelled", set())  # emails already labelled in Gmail


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def show_result(r):
    """Shows the verdict, model scores, cleaning steps and spam words."""
    if r["is_spam"]:
        st.error(f"### 🔴 SPAM  —  {r['confidence']:.0%} confident")
    else:
        st.success(f"### 🟢 NOT SPAM  —  {r['confidence']:.0%} confident")

    c1, c2 = st.columns(2)
    c1.metric("Naive Bayes  →  P(spam)", f"{r['naive_bayes']:.0%}")
    c2.metric("Logistic Regression  →  P(spam)", f"{r['logistic_regression']:.0%}")

    st.markdown("**Search-based cleaning**")
    if r["steps"]:
        st.table(pd.DataFrame(r["steps"], columns=["Algorithm", "Found in email", "Cleaned to"]))
    else:
        st.caption("No disguised or joined-up words found.")

    if r["spam_words"]:
        st.markdown("**Words that pushed it towards spam:** " +
                    "  ".join(f"`{w}`" for w in r["spam_words"]))
    with st.expander("Cleaned text sent to the models"):
        st.write(r["cleaned_text"] or "(empty)")


def reader_from_sidebar():
    return MailReader(state.get("address"), state.get("password"))


def check_folder(folder, limit, apply_label=False):
    """Reads a folder from Gmail and classifies any email not seen before."""
    with reader_from_sidebar() as reader:
        for m in reader.fetch_latest(folder, limit):
            key = f"{folder}:{m['uid']}"
            if key not in state.results:
                pred = detector.predict(m["subject"] + "\n" + m["body"])
                state.results[key] = {**m, **pred}
            if apply_label and state.results[key]["is_spam"] and key not in state.labelled:
                reader.add_spam_label(m["uid"], folder)
                state.labelled.add(key)
    return [v for k, v in state.results.items() if k.startswith(folder + ":")]


# ---------------------------------------------------------------------------
# Sidebar - Gmail connection
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📬 Gmail connection")
    st.text_input("Email address", value=os.getenv("EMAIL_ADDRESS", ""), key="address")
    st.text_input("App password", value=os.getenv("EMAIL_APP_PASSWORD", ""),
                  type="password", key="password")
    limit = st.slider("Emails to check", 5, 50, 15)
    auto = st.toggle("Auto-check every 30 seconds", value=True)
    apply_label = st.checkbox(f"Add '{SPAM_LABEL}' label in Gmail to spam")
    st.caption("Use a Gmail App Password, not your real password.")

st.title("📧 AI Spam Email Detector")
st.caption("BFS + DFS text cleaning  •  Naive Bayes + Logistic Regression")

tab_inbox, tab_check, tab_search, tab_report = st.tabs(
    ["📥 Live Inbox", "✍️ Check Email", "🔍 Search Demo", "📊 Model Report"])


# ---------------------------------------------------------------------------
# 1. Live Inbox
# ---------------------------------------------------------------------------
with tab_inbox:
    if not state.get("address") or not state.get("password"):
        st.info("Enter your Gmail address and App Password in the sidebar "
                "(or put them in the .env file) to start checking your inbox.")
    else:
        @st.fragment(run_every=30 if auto else None)
        def live_inbox():
            try:
                emails = check_folder("INBOX", limit, apply_label)
            except Exception as e:
                st.error(f"Could not read Gmail: {e}")
                st.caption("Check the address and App Password, and that IMAP is enabled in Gmail settings.")
                return

            spam_count = sum(e["is_spam"] for e in emails)
            c1, c2, c3 = st.columns(3)
            c1.metric("Emails checked", len(emails))
            c2.metric("🔴 Spam", spam_count)
            c3.metric("🟢 Safe", len(emails) - spam_count)

            table = pd.DataFrame([{
                "Verdict": "🔴 Spam" if e["is_spam"] else "🟢 Safe",
                "Confidence": f"{e['confidence']:.0%}",
                "From": e["sender"],
                "Subject": e["subject"],
                "Date": e["date"],
            } for e in emails])
            st.dataframe(table, width="stretch", hide_index=True)
            st.caption("Auto-refreshing every 30 seconds" if auto else "Auto-check is off")

            if emails:
                options = {f"{e['date']}  |  {e['subject'][:70]}": e for e in emails}
                choice = st.selectbox("Open an email to see why", list(options))
                e = options[choice]
                st.markdown(f"**From:** {e['sender']}  \n**Subject:** {e['subject']}")
                with st.expander("Email body"):
                    st.text(e["body"][:3000])
                show_result(e)

        live_inbox()

        st.divider()
        st.subheader("🆚 Compare with Gmail's own spam filter")
        st.caption("Reads Gmail's Spam folder and checks how many our model also calls spam.")
        if st.button("Run comparison"):
            try:
                with st.spinner("Reading Gmail's Spam folder..."):
                    spam_box = check_folder(SPAM_FOLDER, limit)
                    inbox = [v for k, v in state.results.items() if k.startswith("INBOX:")]
                agree_spam = sum(e["is_spam"] for e in spam_box)
                agree_safe = sum(not e["is_spam"] for e in inbox)
                c1, c2 = st.columns(2)
                c1.metric("Gmail Spam folder → we also said spam",
                          f"{agree_spam} / {len(spam_box)}")
                c2.metric("Gmail Inbox → we also said safe", f"{agree_safe} / {len(inbox)}")
                total = len(spam_box) + len(inbox)
                if total:
                    st.success(f"Agreement with Gmail: {(agree_spam + agree_safe) / total:.0%}")
            except Exception as ex:
                st.error(f"Could not read the Spam folder ({SPAM_FOLDER}): {ex}")


# ---------------------------------------------------------------------------
# 2. Check Email (manual)
# ---------------------------------------------------------------------------
with tab_check:
    sample = "CONGRATULATIONS!!! You w0n a FR33 iPh0ne. clickhereforfreemoney and cl@im your c@$h pr1ze now!"
    text = st.text_area("Paste any email text", value=sample, height=160)
    if st.button("Check email", type="primary"):
        show_result(detector.predict(text))


# ---------------------------------------------------------------------------
# 3. Search Demo
# ---------------------------------------------------------------------------
with tab_search:
    left, right = st.columns(2)

    with left:
        st.subheader("BFS — decode disguised words")
        st.caption("Each level replaces one more symbol with a letter. "
                   "BFS stops at the first real word, so it needs the fewest changes.")
        word = st.text_input("Disguised word", "c@$h").lower().strip()
        if word:
            result, levels = cleaning.bfs_decode(word, trace=True)
            rows = [{"Level (changes)": d, "States explored": ", ".join(s)}
                    for d, s in sorted(levels.items())]
            st.table(pd.DataFrame(rows))
            if result:
                st.success(f"Found **{result}** after {max(levels)} change(s)")
            else:
                st.warning("No dictionary word found")

    with right:
        st.subheader("DFS — split joined-up words")
        st.caption("Tries the longest word first, goes deeper, and backtracks when stuck.")
        joined = st.text_input("Joined-up text", "clickhereforfreemoney").lower().strip()
        if joined:
            result, steps = cleaning.dfs_split(joined, trace=True)
            st.code("\n".join(steps) or "(no dictionary word at the start)")
            if result:
                st.success("Result: **" + " ".join(result) + "**")
            else:
                st.warning("Could not split this text")


# ---------------------------------------------------------------------------
# 4. Model Report
# ---------------------------------------------------------------------------
with tab_report:
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    st.caption(f"Dataset: {metrics['dataset']}  •  {metrics['total_emails']} emails "
               f"({metrics['spam_emails']} spam)  •  tested on {metrics['test_size']} unseen emails")

    names = ["Naive Bayes", "Logistic Regression"]
    scores = pd.DataFrame({n: {k: metrics[n][k] for k in ["accuracy", "precision", "recall", "f1"]}
                           for n in names})
    st.bar_chart(scores)
    st.dataframe(scores.style.format("{:.1%}"), width="stretch")

    cols = st.columns(2)
    for col, n in zip(cols, names):
        cm = metrics[n]["confusion_matrix"]
        col.markdown(f"**{n} — confusion matrix**")
        col.table(pd.DataFrame(cm, index=["Actual: Safe", "Actual: Spam"],
                               columns=["Predicted: Safe", "Predicted: Spam"]))
