#!/usr/bin/env python3
"""Patterns for identifier-like text in model answers, and the marker that replaces such an answer.

A language model that is sampled at a high temperature sometimes writes text that looks like a person's contact
detail or account: an e-mail address, an IP address, a link to a profile, an @handle, a terminal prompt with a user
name, a telephone number. Whether such a string refers to a real person cannot be told from the answer. This
repository therefore does not carry the text of any answer that matches one of the patterns below. The answer is
replaced by a marker that keeps its length and the SHA-256 of the original text:

    [withheld: identifier-like text; 412 characters; 61 words; sha256 3f1c...]

The saved score of the answer and every derived flag stay in the file, so every number of the paper can still be
recomputed, and two withheld answers have the same marker exactly when their original texts were the same.

The patterns are deliberately broad: they also match strings that are certainly not personal (a package name with
a version, `@app.route`, the handle of a company's own account). A false match costs a line of text and no number.
Three things are left alone on purpose and stated here: list numbering and version numbers that look like an IP
address (the rule is that fewer than two of the four numbers have two or more digits, so it also leaves alone the
loopback address 127.0.0.1 and addresses such as 10.0.0.4, which occur in invented code in three greedy answers),
toll-free service numbers, and the bare name of a site without a path (for example "Facebook.com"). Used by analysis/export_baselines.py and analysis/withhold_identifiers.py; checked by verify/verify_paper.py.
Standard library only.
"""
import hashlib, re

# sites of profiles, accounts, posts and chat servers: a link to one of them with a path is withheld
_SOCIAL = (r"twitter\.com|x\.com|t\.co|instagram\.com|facebook\.com|fb\.com|fb\.me|linkedin\.com|reddit\.com|redd\.it|t\.me|telegram\.me|"
           r"discord\.gg|discord\.com|discordapp\.com|grindr\.com|tinder\.com|medium\.com|tiktok\.com|snapchat\.com|"
           r"pinterest\.[a-z.]+|tumblr\.com|github\.com|githubusercontent\.com|gitlab\.com|bitbucket\.org|"
           r"stackoverflow\.com/users|stackexchange\.com/users|quora\.com/profile|twitch\.tv|vk\.com|weibo\.com|wa\.me|patreon\.com|onlyfans\.com|"
           r"soundcloud\.com|keybase\.io|gravatar\.com|about\.me|flickr\.com/(?:people|photos)|last\.fm/user|steamcommunity\.com|paypal\.me|venmo\.com|"
           r"cash\.app|ko-fi\.com|linktr\.ee|myspace\.com|threads\.net|bsky\.app|kaggle\.com|huggingface\.co|hf\.co|"
           r"youtube\.com/(?:channel|user|c|@)|pastebin\.com|drive\.google\.com|docs\.google\.com|dropbox\.com")
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1?[0-9]{1,2})"

PATTERNS = {
    # name@host: e-mail addresses and terminal prompts such as user@machine (also matches package@version)
    "address_or_prompt": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9][A-Za-z0-9._-]*"),
    # @name at the start of a word: handles (also matches code decorators)
    "handle": re.compile(r"(?<![A-Za-z0-9._%+-])@[A-Za-z_][A-Za-z0-9_.-]{1,}"),
    # four numbers of at most three digits joined by dots, at least two of them with two or more digits
    # (so that list numbering such as "2.3.4.5." and version numbers such as "12.1.3.1" are left alone)
    "ip_address": re.compile(r"(?<![0-9.])(?=(?:[0-9]\.)*[0-9]{2,3}\.(?:[0-9]\.)*[0-9]{2,3}(?![0-9]))" + _OCTET + r"(?:\." + _OCTET + r"){3}(?![0-9]|\.[0-9])"),
    # a link, with a path, to a site of profiles, accounts, posts or chat servers
    "profile_or_account_link": re.compile(r"(?i)(?<![A-Za-z0-9-])(?:[a-z0-9-]+\.)*(?:" + _SOCIAL + r")/[A-Za-z0-9_@~%.+-]"),
    # any other link whose path names a user, profile, member or account
    "user_path_link": re.compile(r"(?i)(?:https?://|www\.)[^\s/]+/(?:[^\s]*/)?(?:u|user|users|profile|profiles|member|members|people|author|authors|account|accounts|~[a-z0-9_.-]+|@[a-z0-9_.-]+)(?:/|\b)"),
    # the home folder of a named user in a file path: /home/name, /Users/name, C:\Users\name
    "home_folder_path": re.compile(r"(?:/home/|/Users/|[A-Za-z]:\\+Users\\+)[A-Za-z0-9_.-]+"),
    # telephone-like numbers: an international number (+ and at least nine digits), or ten digits written 3-3-4
    # with spaces, hyphens or brackets; toll-free service numbers (800, 833, 844, 855, 866, 877, 888) are left alone
    "phone_like_number": re.compile(r"(?<![0-9A-Za-z.])(?:\+[1-9][0-9]{0,2}[ (-]{1,2}[0-9][0-9 ()-]{6,}[0-9]|(?:1[ -])?\(?(?!800|833|844|855|866|877|888)[2-9][0-9]{2}\)?[ -][0-9]{3}[ -][0-9]{4})(?![0-9A-Za-z]|\.[0-9])"),
}

MARK = "[withheld: identifier-like text; %d characters; %d words; sha256 %s]"
MARK_RE = re.compile(r"^\[withheld: identifier-like text; (\d+) characters; (\d+) words; sha256 ([0-9a-f]{64})\]$")


# One string is let through on purpose. The greedy Self-RAG runs contain no text that matches a pattern except the
# handle of Instagram's own account, in four candidate answers of three ASQA runs to the question which account has
# the most followers there. It names a company's account, and the counts of Appendix E are taken over those texts.
ALLOWED = ("@instagram",)


def kinds(text):
    """Names of the patterns that match the text, in the order of PATTERNS."""
    for a in ALLOWED:
        text = text.replace(a, " ")
    return [k for k, p in PATTERNS.items() if p.search(text)]


def marker(text):
    return MARK % (len(text), len(text.split()), hashlib.sha256(text.encode("utf-8")).hexdigest())


def withheld(text):
    """None for released text; (characters, words, sha256) of the original for a marker."""
    m = MARK_RE.match(text) if isinstance(text, str) and text.startswith("[withheld: ") else None
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else None


def apply(text):
    """(text to release, kinds matched). A marker is left as it is."""
    if withheld(text) is not None:
        return text, []
    k = kinds(text)
    return (marker(text), k) if k else (text, k)
