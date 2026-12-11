"""
mail_reader.py - Connects to Gmail (or any IMAP mail server) and reads emails.

Uses Python's built-in imaplib, so no extra service is needed.
Login uses a Gmail *App Password* stored in the .env file.

Emails are read with BODY.PEEK, so reading them does NOT mark them as read.
"""

import email
import imaplib
import os
import re
from email.header import decode_header, make_header
from email.utils import parsedate_to_datetime

from dotenv import load_dotenv

load_dotenv()

IMAP_SERVER = os.getenv("IMAP_SERVER", "imap.gmail.com")
SPAM_FOLDER = os.getenv("SPAM_FOLDER", "[Gmail]/Spam")
SPAM_LABEL = "AI-Spam"


def _decode(value):
    """Decodes headers like =?UTF-8?B?...?= into normal text."""
    try:
        return str(make_header(decode_header(value or "")))
    except Exception:
        return value or ""


def _get_body(msg):
    """Returns the plain-text body (falls back to HTML with tags removed)."""
    plain, html = "", ""
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.get_content_disposition() == "attachment":
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        text = payload.decode(part.get_content_charset() or "utf-8", errors="ignore")
        if ctype == "text/plain" and not plain:
            plain = text
        elif ctype == "text/html" and not html:
            html = text
    if plain.strip():
        return plain
    html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    html = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", html).strip()


class MailReader:
    def __init__(self, address=None, app_password=None, server=None):
        self.address = address or os.getenv("EMAIL_ADDRESS", "")
        # Gmail shows app passwords with spaces ("abcd efgh ..."), remove them
        self.password = (app_password or os.getenv("EMAIL_APP_PASSWORD", "")).replace(" ", "")
        self.server = server or IMAP_SERVER
        self.conn = None

    # --- connection -------------------------------------------------------
    def connect(self):
        if not self.address or not self.password:
            raise ValueError("Email address or app password missing (check your .env file)")
        self.conn = imaplib.IMAP4_SSL(self.server)
        self.conn.login(self.address, self.password)
        return self

    def close(self):
        if self.conn:
            try:
                self.conn.logout()
            except Exception:
                pass

    def __enter__(self):
        return self.connect()

    def __exit__(self, *args):
        self.close()

    # --- reading ----------------------------------------------------------
    def fetch_latest(self, folder="INBOX", limit=20):
        """Returns the newest `limit` emails from a folder (newest first)."""
        status, _ = self.conn.select(f'"{folder}"', readonly=True)
        if status != "OK":
            raise ValueError(f"Folder not found: {folder}")
        _, data = self.conn.uid("search", None, "ALL")
        uids = data[0].split()[-limit:]

        emails = []
        for uid in reversed(uids):
            _, msg_data = self.conn.uid("fetch", uid, "(BODY.PEEK[])")
            if not msg_data or not isinstance(msg_data[0], tuple):
                continue
            msg = email.message_from_bytes(msg_data[0][1])
            try:
                date = parsedate_to_datetime(msg.get("Date")).strftime("%d %b %H:%M")
            except Exception:
                date = ""
            emails.append({
                "uid": uid.decode(),
                "folder": folder,
                "sender": _decode(msg.get("From")),
                "subject": _decode(msg.get("Subject")) or "(no subject)",
                "date": date,
                "body": _get_body(msg),
            })
        return emails

    # --- acting -----------------------------------------------------------
    def add_spam_label(self, uid, folder="INBOX", label=SPAM_LABEL):
        """Adds the 'AI-Spam' label to an email in Gmail (does not delete it)."""
        self.conn.create(label)            # error if it already exists -> ignored
        self.conn.select(f'"{folder}"')
        status, _ = self.conn.uid("copy", uid, label)
        return status == "OK"


if __name__ == "__main__":
    # Quick test:  python mail_reader.py
    with MailReader() as reader:
        for m in reader.fetch_latest(limit=5):
            print(m["date"], "|", m["sender"], "|", m["subject"])
