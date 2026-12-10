#!/usr/bin/env python3
"""Who says what: a fine-tuned model reads a book and gives every line of direct speech a speaker.

    ./annotate.py book.epub
    ./annotate.py book.epub --limit 100     a check on the first 100 segments

The book is an .epub or a text file. The result is a folder named after it (--out names another):

    text.txt         the book as the model reads it: one paragraph per line, speech in “ ”
    segments.jsonl   every direct-speech segment as start and end offsets into text.txt
    answers.jsonl    the model's answer to every segment, in order
    speakers.json    the result: the characters, and the speaker of every segment

The model reads the book front to back, one segment at a time, and keeps a catalog of characters
while it does: for each segment it assigns an entry, creates one, updates one (and assigns it), or
says the quoted text is not speech. Every answer goes into the next prompt, so the reading is
strictly sequential. Each answer is written down at once: stop with ctrl-c at any time, and the
same command continues from there.

Needs nltk (pip install nltk) for its sentence splitter and llama.cpp's llama-server, which the
script starts itself: the one on the PATH, or $LLAMA_SERVER, or --llama-server.

The model (2.5 GB) is downloaded from Hugging Face on the first run and kept in
~/.cache/speaker_annotation. --model or $SPEAKER_MODEL names a local .gguf file instead.
"""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET
import argparse
import bisect
import collections
import hashlib
import json
import os
import posixpath
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile

#
# What the model (catalog-v9) was trained on. These are properties of the model, not settings: a
# run under other values asks it a question it has never seen.
#
WINDOW = 200                # words of the book shown either side of the segment
LONG, KEEP = 150, 75        # a segment over LONG words is shown as its first and last KEEP
IDS = 999                   # every prompt shows the catalog under fresh ids from c001..c999
DESC_WORDS = 70             # an entry is cut to this many words
# the word after an entry's id says how many words ago that character last spoke
RECENCY = ((250, "now"), (600, "near"), (3000, "far"), (10 ** 9, "past"))
MARKS = ("▶", "◀")          # around the segment inside the passage
SPEAKER = ("◆", "◆")        # around the id that follows an already decided segment
NOT_SPEECH = "-"            # that id, for a segment decided as not speech
CLOSERS = "”’\"'"           # a mark goes after the closing quote, not before it
ACTIONS = ("assign", "create", "not_speech", "update")

TEMPS = (0.0, 0.3, 0.6, 0.8, 1.0)       # an answer that does not parse fails the same way at 0
CONTEXT = 8192              # tokens; the longest prompts of a long book stay under a third of it

MODEL_URL = "https://huggingface.co/Gradwanderung/speaker-annotation/resolve/main/catalog-v9-Q4_K_M.gguf"
MODEL_SHA256 = "b746a7db42fd6b4f95c4f4c1fec7d6eff80c38254d5cda6572b13766b000e853"

#
# ---------------------------------------------------------------- epub -> text
#
# An epub is a zip of html documents plus a manifest (the opf) that says which of them make up
# the book and in what order (the spine). Reading it directly rather than shelling out to
# pandoc costs a page of code and buys the thing that matters here: the html already marks
# paragraphs with <p>, so paragraph boundaries are read off the markup instead of guessed back
# out of a flattened plain-text rendering.
#

def _local(tag):
    # ElementTree reports namespaced tags as "{uri}name"; nothing here cares about the uri
    return tag.rsplit("}", 1)[-1]

def _resolve(base, href):
    # hrefs in the opf are relative to the opf's own folder, may be percent-encoded, and may
    # carry a #fragment that names a spot inside the document rather than a different file
    if not href:
        return ""
    href = unquote(href.split("#")[0])
    return posixpath.normpath(posixpath.join(base, href)) if base else href

class _Document(HTMLParser):
    # html -> a list of paragraphs. Block-level tags open and close paragraphs; inline tags
    # (<i>, <em>, <span>) contribute their text and nothing else. <br> counts as a hard break
    # because that is what it is used for in verse and letters, where the line is the unit.
    BLOCK = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "li", "dd", "dt",
             "td", "th", "tr", "pre", "figcaption", "section", "article", "header", "footer",
             "aside", "main", "body", "center"}
    SKIP  = {"script", "style", "head"}
    BREAK = {"br", "hr"}

    def __init__(self):
        super().__init__(convert_charrefs = True)
        self.paragraphs : list[str] = []
        self.title = ""
        self.links = 0
        self._buffer : list[str] = []
        self._skip = 0
        self._in_title = False

    def _flush(self):
        line = " ".join("".join(self._buffer).split())
        self._buffer = []
        if line:
            self.paragraphs.append(line)

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "a":
            self.links += 1
        elif tag in self.BLOCK or tag in self.BREAK:
            self._flush()

    def handle_startendtag(self, tag, attrs):
        # <br/> arrives here rather than through handle_starttag
        if tag in self.BREAK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if self._in_title:
            self.title += data          # <title> lives inside <head>, so check it before SKIP
        elif not self._skip:
            self._buffer.append(data)

    def close(self):
        super().close()
        self._flush()

def _spine(archive):
    # container.xml -> the opf -> the manifest (every file) and the spine (the reading order)
    container = ET.fromstring(archive.read("META-INF/container.xml"))
    opf_name = next(e.get("full-path") for e in container.iter() if _local(e.tag) == "rootfile")
    opf = ET.fromstring(archive.read(opf_name))
    base = posixpath.dirname(opf_name)

    manifest, roles, book_title = {}, {}, ""
    for e in opf.iter():
        name = _local(e.tag)
        if name == "item":
            manifest[e.get("id")] = (_resolve(base, e.get("href")), e.get("properties") or "")
        elif name == "reference":
            # the <guide> is where an epub says "this file is the cover / the table of contents"
            roles[_resolve(base, e.get("href"))] = (e.get("type") or "").lower()
        elif name == "title" and not book_title and (e.text or "").strip():
            book_title = e.text.strip()

    order = []
    for e in opf.iter():
        if _local(e.tag) == "itemref":
            item = manifest.get(e.get("idref"))
            if item:
                order.append((item[0], item[1], (e.get("linear") or "yes").lower()))
    return book_title, roles, order

#
# Front and back matter. A novel's epub is not only the novel: it opens with a cover, a title
# page, a copyright notice and a table of contents, and it closes with an afterword, appendices,
# an "also by this author" list and -- in one of the sample files -- a full 23,000-character
# teaser chapter of the *next* book. None of that should be read aloud, and none of it should
# reach the speaker attribution, where a glossary of invented terms is pure noise.
#
# There is no flag in the format that marks it, so it is recognised by what it looks like.
#

# titles that give the document away. STRONG ones settle it whatever the length, and once one
# of them turns up past the start of the story it marks where the back matter begins. WEAK ones
# are also ordinary words, so they only count against a document too short to be a chapter.
STRONG_MATTER = re.compile(
    r"\b(copyright|acknowledg\w*|afterword|appendix|also by|by the same author|"
    r"titles available|newsletter|glossary|bibliography|praise for|a conversation (with|between)|"
    r"reading group guide|about the (author|publisher))\b", re.I)
WEAK_MATTER = re.compile(
    r"\b(cover|title page|half title|contents|dedication|information|epigraph|"
    r"index|excerpt|teaser|preview|colophon)\b", re.I)

COPYRIGHT_TEXT = re.compile(r"\b(all rights reserved|ISBN)\b", re.I)

HEADING = 80        # a first line this short is the document's heading, not its prose

GUIDE_MATTER = {"cover", "toc", "copyright-page", "acknowledgements", "bibliography",
                "colophon", "glossary", "index", "loi", "lot", "notes", "dedication", "title-page"}

MIN_STORY   = 1000      # a document this long, and not otherwise flagged, is a chapter
SHORT_MATTER = 2000     # below this a WEAK title is taken at face value
LEAD_IN      = 400      # a short unflagged document just before chapter one is its heading

def _squash(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())

def _flag(document, book_title, dominant_title):
    # why this document is not story text, or "" if it is
    title = document["title"]
    size  = document["chars"]
    # what the document calls itself: its <title>, plus its first line when that line is short
    # enough to be a heading. Reading further would match a chapter that merely happens to
    # mention "also by" or "praise for" in its prose.
    first = document["paragraphs"][0] if document["paragraphs"] else ""
    label = title + " | " + (first if len(first) <= HEADING else "")

    if document["role"] in GUIDE_MATTER:
        return "guide:" + document["role"]
    if "nav" in document["properties"]:
        return "nav-document"
    if document["linear"] == "no":
        return "linear=no"
    # a table of contents is mostly links: many of them, with little text between
    if document["links"] >= 10 and document["links"] >= size / 200:
        return "link-density"
    if _squash(" ".join(document["paragraphs"])) == _squash(book_title) and book_title:
        return "title-page"
    if STRONG_MATTER.search(label):
        return "back-matter"
    if size < SHORT_MATTER and WEAK_MATTER.search(label):
        return "matter-title"
    # a copyright page does not always say so in its title (Gilead's opens with the imprint,
    # "VIRAGO"), but it always carries the notice. A chapter is never this short and never has one.
    if size < SHORT_MATTER and COPYRIGHT_TEXT.search(" ".join(document["paragraphs"])):
        return "copyright-text"
    # some books stamp every chapter's <title> with the book's own name. When
    # that is the house style, a document carrying a *different* book's name is an
    # advertisement or a teaser chapter for it, however long it runs.
    if dominant_title and title.strip() and _squash(book_title) not in _squash(title):
        return "other-book"
    return ""

def _story_documents(documents, book_title):
    # is stamping the book's name into every <title> this file's habit?
    titled = [d for d in documents if d["title"].strip()]
    matching = [d for d in titled if _squash(book_title) and _squash(book_title) in _squash(d["title"])]
    dominant_title = len(titled) > 4 and len(matching) >= 0.6 * len(titled)

    for d in documents:
        d["flag"] = _flag(d, book_title, dominant_title)

    story = [i for i, d in enumerate(documents) if not d["flag"] and d["chars"] >= MIN_STORY]
    if not story:
        for d in documents:
            d["kept"] = not d["flag"] and d["chars"] > 0
        return documents

    # Back matter cannot come before most of the book. "Also by" pages often sit in the front,
    # behind an author bio long enough to pass for a chapter -- Gilead's bio, then its "Also by",
    # cut the book off before its first page. So a cut that would throw away more story than it
    # keeps means what came before it was front matter: the story starts after it instead.
    while True:
        cut = next((i for i in range(story[0] + 1, len(documents))
                    if documents[i]["flag"] == "back-matter"), len(documents))
        kept = sum(documents[i]["chars"] for i in story if i < cut)
        lost = sum(documents[i]["chars"] for i in story if i > cut)
        if lost <= kept:
            break
        story = [i for i in story if i > cut]

    first = story[0]
    # chapter one's heading ("– CHAPTER ONE –", "PART ONE") and any epigraph sit in their own
    # short documents just ahead of the first chapter; reach back over them so the book does
    # not start mid-heading, and stop at the first thing that is recognisably front matter.
    while first > 0 and not documents[first-1]["flag"] and 0 < documents[first-1]["chars"] <= LEAD_IN:
        first -= 1

    # Back matter does not interleave with chapters: the first appendix or afterword past the
    # start of the story ends the book. Without this an unlabelled piece of back matter after
    # it -- an interview, a preview of the sequel -- would still count as a chapter and pull
    # the end of the book back out past everything in between.
    last = max(i for i in story if i < cut)

    for i, d in enumerate(documents):
        d["kept"] = first <= i <= last and not d["flag"] and d["chars"] > 0
    return documents

def epub_documents(path):
    # every document of the spine, in reading order, with the verdict on each. extract_epub is
    # the one-line version of this; this form exists so the test ui can show what was dropped.
    archive = zipfile.ZipFile(path)
    book_title, roles, order = _spine(archive)

    documents = []
    for href, properties, linear in order:
        try:
            raw = archive.read(href).decode("utf-8", "replace")
        except KeyError:
            continue
        parser = _Document()
        parser.feed(raw)
        parser.close()
        documents.append({
            "href"       : href,
            "title"      : " ".join(parser.title.split()),
            "properties" : properties,
            "linear"     : linear,
            "role"       : roles.get(href, ""),
            "links"      : parser.links,
            "paragraphs" : parser.paragraphs,
            "chars"      : sum(len(p) for p in parser.paragraphs),
        })
    return book_title, _story_documents(documents, book_title)

def extract_epub(path):
    # the story, one paragraph per line, with a blank line between paragraphs so that the
    # convention normalize() sees is the unambiguous one
    _, documents = epub_documents(path)
    story = []
    for d in documents:
        if not d["kept"]:
            continue
        for n, paragraph in enumerate(d["paragraphs"]):
            # Some epubs cut a chapter into several files without respecting paragraphs: one of
            # the sample books ends a file on `... said the teacher. "Her` and opens the next on
            # `voice was calm.”`. Joined as two paragraphs that leaves an unclosed quote in
            # the first and an orphan fragment in the second, and the speech between them is
            # lost. Only the *first* paragraph of a file can be such a continuation -- inside a
            # file a lower-case opening is ordinary and must be left alone. Measured across the
            # sample books this fires 5 times on that book and not at all on the other five.
            if n == 0 and story and paragraph[:1].islower():
                story[-1] = story[-1].rstrip() + " " + paragraph.lstrip()
            else:
                story.append(paragraph)
    return "\n\n".join(story) + "\n"

#
# ------------------------------------------------------------------- normalize
#

# characters that are only ever whitespace once the typography is gone
INVISIBLE = {"﻿" : "", "​" : "", "‌" : "", "‍" : "", "­" : ""}
SPACES = "              　"

# every way a book might write a quotation mark, folded onto the two levels we keep
QUOTE_MAP = {
    "«" : "“", "»" : "”", "„" : "“", "‟" : "“", "〝" : "“", "〞" : "”", "《" : "“", "》" : "”",
    "＂" : '"', "‹" : "‘", "›" : "’", "‚" : "‘", "＇" : "'",
}

def _clean_characters(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for bad, good in INVISIBLE.items():
        text = text.replace(bad, good)
    for space in SPACES:
        text = text.replace(space, " ")
    text = text.replace("\t", " ")
    return text

def _split_paragraphs(text):
    # Two conventions are in the wild: a blank line between paragraphs (with the paragraph
    # possibly hard-wrapped across several lines), and one line per paragraph with no blank
    # lines at all. Telling them apart by counting is enough -- if blank lines are used as
    # separators at all, there are a great many of them.
    singles = text.count("\n")
    doubles = text.count("\n\n")
    chunks = text.split("\n\n") if doubles > 0.01 * (singles + 1) else text.split("\n")
    return [" ".join(chunk.split()) for chunk in chunks if chunk.strip()]

def _unify_quotes(text):
    for bad, good in QUOTE_MAP.items():
        text = text.replace(bad, good)
    text = _curl_apostrophes(text)
    text = _curl_double_quotes(text)
    return text

def _curl_apostrophes(text):
    # ' is three different things. Inside a word it is an apostrophe; at the start of a word it
    # is either an opening quote or a dropped letter ('tis, 'em); after a word it is either a
    # closing quote or a dropped letter (doin'). Only the shape is available here, so the
    # ambiguous cases are guessed and the pairing pass below gets the final say -- and in a
    # book that quotes with " the single marks never reach direct_speech anyway.
    out = list(text)
    for i, c in enumerate(text):
        if c != "'":
            continue
        prev = text[i-1] if i > 0 else "\n"
        succ = text[i+1] if i + 1 < len(text) else "\n"
        if prev.isalnum() and succ.isalnum():
            out[i] = "’"                # don't, Mara's
        elif not prev.isalnum() and succ.isalnum():
            out[i] = "‘"                # opening a quote, or 'tis -- opening is the safer read
        else:
            out[i] = "’"                # closing a quote, or doin'
    return "".join(out)

def _curl_double_quotes(text):
    # " is the same character opening and closing, so it is decided by what precedes it
    out = list(text)
    for i, c in enumerate(text):
        if c != '"':
            continue
        prev = text[i-1] if i > 0 else "\n"
        out[i] = "“" if prev.isspace() or prev in "([{—–-" else "”"
    return "".join(out)

def _repair_closing_quotes(text):
    # Scraped text gets the two marks confused. One of the sample epubs ends interrupted
    # speech with “ rather than ” 74 times ("I didn’t-“), which leaves the quote open and runs
    # the speech on into the rest of the scene.
    #
    # Typography settles it: an opening mark is preceded by a space or a bracket, never glued
    # to the end of a word. So a “ that is glued to what precedes it, while a quote is already
    # open, is a closing mark whatever it is drawn as.
    out = list(text)
    is_open = False
    for i, c in enumerate(text):
        prev = text[i-1] if i > 0 else "\n"
        succ = text[i+1] if i + 1 < len(text) else "\n"
        opening_place = prev.isspace() or prev in "([{"

        if c == "\n":
            is_open = False             # a paragraph break also ends the quote's reach
        elif c == "“":
            if is_open and not opening_place:
                out[i] = "”"            # glued to a word while a quote is open: it closes
                is_open = False
            else:
                is_open = True
        elif c == "”":
            if not is_open and opening_place and (succ.isalnum() or succ in "‘’—–"):
                out[i] = "“"            # standing where an opening mark stands: it opens
                is_open = True
            else:
                is_open = False
    return "".join(out)

def _repair_single_openers(text):
    # The mirror of the damage above: another sample epub opens a speech with ‘ 31 times and
    # then closes it with ” ("‘We should go,” she said."). The opener is invisible to
    # the double-quote span finder, so the speech is either lost outright or swallowed by a
    # neighbouring one.
    #
    # The rule is narrow on purpose: only a ‘ that is actually closed by a ”, with no “ opened
    # between the two and none open already. A nested quotation inside a speech always sits
    # inside an open “, so it can never match -- which is what keeps this off the book of
    # the repair above, where 923 ‘ marks are doing legitimate work. Measured across the
    # sample books it fires 31 times on this one epub and zero times on the other five.
    out = list(text)
    depth, pending = 0, None
    for i, c in enumerate(text):
        if c == "\n":
            depth, pending = 0, None                    # a paragraph break settles everything
        elif c == "“":
            depth += 1
            pending = None
        elif c == "”":
            if depth > 0:
                depth -= 1
            elif pending is not None:
                out[pending] = "“"
                pending = None
        elif c == "‘" and depth == 0:
            pending = i
    return "".join(out)

def _single_quote_book(text):
    # British-style books set dialogue in ‘...’ and the quote-inside-a-quote in “...”, which is
    # exactly the other way round from everyone else. Whichever mark opens more lines wins.
    opens_single = len(re.findall(r"(?:^|[\s(\[])‘", text, flags = re.MULTILINE))
    opens_double = len(re.findall(r"(?:^|[\s(\[])“", text, flags = re.MULTILINE))
    return opens_single > opens_double

#
# Swapping the two quote levels is the one genuinely hard piece of normalisation, because ’ is
# also the apostrophe and no rule settles a single mark on its own. Contractions ("Don’t") and
# possessives ("Mara’s") are easy, but dialect drops letters everywhere -- "Where you goin’
# then?", "’Course I am." -- and a dropped letter looks exactly like a quoted single
# word ("she always called him ‘Uncle’ at home"). Judging mark by mark closes a dialect
# speaker's speech at the first dropped g.
#
# So the marks are paired instead: each opening ‘ takes the best closing candidate up to the
# next opening quote or the end of the paragraph, strong candidates first.
#

CLOSE_AFTER  = ",.!?;:…-—–*"
CLOSING_INNER = "’”"        # a nested quote may close immediately before the outer one

def _closer_class(text, i):
    # how good a candidate is the ’ at i for *closing* a quote?
    #   None  it cannot -- it is an apostrophe
    #   1     strong: the speech ends on punctuation, which British typography puts inside the
    #         quotes. No apostrophe ever looks like this.
    #   2     weak: a word ends and something non-alphanumeric follows. That is the quoted
    #         single word ‘Uncle’ -- and also every elision, which is why it must lose to a 1.
    prev = text[i-1] if i > 0 else "\n"
    succ = text[i+1] if i + 1 < len(text) else "\n"
    if prev.isalnum() and succ.isalnum():
        return None                     # inside a word: Don’t, Mara’s
    if not prev.isalnum() and succ.isalpha():
        return None                     # leading elision: ’em, ’ot, ’ere
    if prev in CLOSE_AFTER:
        return 1
    if prev.isalnum() or prev in CLOSING_INNER:
        return 2
    return None

def _swap_quote_levels(text):
    out = list(text)
    taken : set[int] = set()

    offset = 0
    for line in text.split("\n"):
        opens = [offset + m.start() for m in re.finditer(r"(?<![A-Za-z0-9])‘", line)]
        for n, start in enumerate(opens):
            limit = opens[n+1] if n + 1 < len(opens) else offset + len(line)
            chosen = None
            for want in (1, 2):
                for i in range(start + 1, limit):
                    if text[i] == "’" and i not in taken and _closer_class(text, i) == want:
                        chosen = i
                        break
                if chosen is not None:
                    break
            if chosen is None:
                # No closer in the paragraph, which is what a speech running on into the next
                # paragraph looks like: British typography reopens every paragraph of it and
                # closes only the last. The opening mark is still an opening mark, so convert
                # it and let the span end with the paragraph. (Nothing else can look like this
                # -- an elision is written with ’, never ‘, so an unmatched ‘ is real speech.)
                out[start] = "“"
                continue
            out[start], out[chosen] = "“", "”"
            taken.add(chosen)
        offset += len(line) + 1

    # the inner level moves down to single quotes -- but not onto the marks just written
    for i, c in enumerate(text):
        if c == "“":
            out[i] = "‘"
        elif c == "”":
            out[i] = "’"
    return "".join(out)

def normalize(text):
    # the reference text: one paragraph per line, no blank lines, dialogue in “...”
    text = _clean_characters(text)
    text = "\n".join(_split_paragraphs(text))
    text = _unify_quotes(text)
    if _single_quote_book(text):
        text = _swap_quote_levels(text)
    return _repair_single_openers(_repair_closing_quotes(text))

#
# ----------------------------------------------------------------------- spans
#

def paragraphs(text):
    # normalize() already made one line one paragraph, so this only has to hand back the lines
    spans, offset = [], 0
    for line in text.split("\n"):
        if line.strip():
            spans.append((offset, offset + len(line)))
        offset += len(line) + 1
    return spans

def _trim(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end-1].isspace():
        end -= 1
    return start, end

def direct_speech(text):
    # Pair “ with ” inside each paragraph. A paragraph is a hard boundary: a speech that runs
    # over several paragraphs reopens with “ on each of them and only closes on the last, which
    # is exactly the convention this produces one span per paragraph for.
    spans = []
    for p_start, p_end in paragraphs(text):
        i = p_start
        while i < p_end:
            if text[i] != "“":
                i += 1
                continue
            close  = text.find("”", i + 1, p_end)
            reopen = text.find("“", i + 1, p_end)

            if close >= 0 and (reopen < 0 or close < reopen):
                end, resume = close, close + 1          # the ordinary, closed quote
            elif reopen >= 0:
                end, resume = reopen, reopen            # closing mark dropped before the next
            else:
                end, resume = p_end, p_end              # runs on into the next paragraph

            start, end = _trim(text, i + 1, end)
            if start < end:
                spans.append((start, end))
            i = resume
    return spans

#
# ---------------------------------------------------------------------- window
#
# What the model is shown of the book around a segment: whole sentences, WINDOW words either side.
#

def sentences(text):
    """Sentence spans of a whole text, never crossing a paragraph. nltk's punkt splitter, which
    knows that "Mr. Smith" is not two sentences."""
    try:
        import nltk
    except ImportError:
        raise SystemExit("this needs nltk for its sentence splitter:  pip install nltk")
    try:
        punkt = nltk.data.load("tokenizers/punkt_tab/english.pickle")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
        punkt = nltk.data.load("tokenizers/punkt_tab/english.pickle")
    spans = []
    for a, z in paragraphs(text):
        # a paragraph punkt makes nothing of is one sentence, so no text falls through
        spans += [(a + x, a + y) for x, y in punkt.span_tokenize(text[a:z])] or [(a, z)]
    return spans


def shorten(line):
    """A line over LONG words as its first and last KEEP words. The end stays: letters are signed
    there, and the tag that names the speaker follows it."""
    w = line.split()
    if len(w) <= LONG:
        return line
    return " ".join(w[:KEEP]) + " … " + " ".join(w[-KEEP:])


class Book:
    """A book folder: the normalized text, its direct-speech segments, and what the prompt needs
    to know about both."""

    def __init__(self, root):
        self.text = (root / "text.txt").read_text(encoding="utf-8")
        self.spans = [(r["start"], r["end"]) for r in read_jsonl(root / "segments.jsonl")]
        self.starts = [a for a, _ in self.spans]
        # what the catalog shuffle is seeded with, besides the segment
        self.seed = hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]
        self.sents = sentences(self.text)
        self.sent_starts = [a for a, _ in self.sents]
        self.sent_words = [len(self.text[a:z].split()) for a, z in self.sents]
        self.word_starts = [m.start() for m in re.finditer(r"\S+", self.text)]

    def words_between(self, a, b):
        return bisect.bisect_left(self.word_starts, b) - bisect.bisect_left(self.word_starts, a)

    def _grow(self, order, edge):
        # take a sentence while it brings the count closer to WINDOW than leaving it out: the
        # window then averages out at WINDOW, instead of always under or always over it
        n = 0
        for k in order:
            w = self.sent_words[k]
            if abs(n + w - WINDOW) > abs(n - WINDOW):
                break
            n, edge = n + w, k
        return edge

    def window(self, s, e):
        """-> (lo, hi): the character span to show for the segment [s, e)."""
        j0 = max(0, bisect.bisect_right(self.sent_starts, s) - 1)
        j1 = j0
        while j1 + 1 < len(self.sents) and self.sents[j1 + 1][0] < e:
            j1 += 1
        first = self._grow(range(j0 - 1, -1, -1), j0)
        last = self._grow(range(j1 + 1, len(self.sents)), j1)
        return self.sents[first][0], self.sents[last][1]

    def passage(self, i, marks):
        """-> (the window around segment i with its marks in place, the segment as shown).

        marks: segment -> the id to show after it. Only segments before i that lie wholly inside
        the window carry one; the ones after i are not decided yet when the model reads this."""
        s, e = self.spans[i]
        lo, hi = self.window(s, e)
        cuts = [(s, MARKS[0]), (e, MARKS[1])]
        for j in range(bisect.bisect_left(self.starts, lo), i):
            b = self.spans[j][1]
            if b > hi or j not in marks:
                continue
            after = b + 1 if b < len(self.text) and self.text[b] in CLOSERS else b
            cuts.append((after, SPEAKER[0] + marks[j] + SPEAKER[1]))
        out, pos = [], lo
        for at, mark in sorted(cuts, key=lambda c: c[0]):
            out.append(self.text[pos:at])
            out.append(mark)
            pos = at
        out.append(self.text[pos:hi])
        body, seg = "".join(out), self.text[s:e]
        if len(seg.split()) > LONG:
            body = body.replace(MARKS[0] + seg + MARKS[1], MARKS[0] + shorten(seg) + MARKS[1])
        return body, shorten(seg)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ingest(source, root):
    """Write text.txt and segments.jsonl. A folder that has them keeps them: every answer is keyed
    to a segment's position in segments.jsonl."""
    if (root / "segments.jsonl").exists():
        return
    if source.suffix.lower() == ".epub":
        raw = extract_epub(str(source))
    else:
        raw = source.read_text(encoding="utf-8", errors="replace")
    body = normalize(raw)
    root.mkdir(parents=True, exist_ok=True)
    (root / "text.txt").write_text(body, encoding="utf-8")
    with open(root / "segments.jsonl", "w", encoding="utf-8") as f:
        for i, (a, b) in enumerate(direct_speech(body)):
            f.write(json.dumps({"i": i, "start": a, "end": b}) + "\n")


#
# --------------------------------------------------------------------- reading
#
#   first                               (v9 was trained with this line on top)
#
#   CATALOG                             every character so far, in a fresh random order under
#   [c655 far] the innkeeper            fresh random ids on every prompt, so an id means nothing
#   [c417 now] Mara                     beyond this one prompt
#
#   PASSAGE
#   ... “You are late,”◆c417◆           the window, an id after every segment already decided
#   “▶Sit by the stove.◀” ...           and the segment in question between the marks
#
#   SEGMENT
#   Sit by the stove.
#

def wrap(description, width=76, indent=7):
    out, line = [], ""
    for word in description.split():
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = word if not line else line + " " + word
    if line:
        out.append(line)
    return ("\n" + " " * indent).join(out)


class Reading:
    """The reading so far: the catalog, the answers, and where each entry last spoke."""

    def __init__(self, book):
        self.book = book
        self.desc = {}              # key -> entry, in the order the entries were made
        self.answers = {}           # segment -> key, or "not_speech"
        self.last_end = {}          # key -> the offset where that entry's last line ended

    def prompt(self, i):
        """-> (prompt, schema, {id as shown -> key}).

        The schema is what the answer is held to while it is written, so that a malformed answer
        and an id that is not on the page cannot be written at all. The shuffle is seeded by book
        and segment, so a run that is continued asks the question it would have asked."""
        book = self.book
        rng = random.Random(int(hashlib.sha256(("%s|%d" % (book.seed, i)).encode()).hexdigest()[:16], 16))
        keys = list(self.desc)
        rng.shuffle(keys)
        ids = ["c%03d" % n for n in rng.sample(range(1, IDS + 1), len(keys))]
        shown = dict(zip(keys, ids))
        marks = {j: NOT_SPEECH if k == "not_speech" else shown[k] for j, k in self.answers.items()}
        body, segment = book.passage(i, marks)

        lines = ["CATALOG" + ("  (empty — no characters yet)" if not keys else "")]
        for k in keys:
            ago = book.words_between(self.last_end[k], book.spans[i][0])
            recency = next(name for limit, name in RECENCY if ago <= limit)
            lines.append("[%s %s] %s" % (shown[k], recency, wrap(self.desc[k])))
        prompt = "first\n\n" + "\n\n".join(["\n".join(lines), "PASSAGE\n" + body, "SEGMENT\n" + segment])

        schema = {"type": "object",
                  "properties": {"action": {"type": "string", "enum": list(ACTIONS)},
                                 "id": {"type": "string"},
                                 "description": {"type": "string"}},
                  "required": ["action"], "additionalProperties": False}
        if ids:
            schema["properties"]["id"]["enum"] = ids
        else:                       # nobody to assign or update yet
            schema["properties"]["action"]["enum"] = ["create", "not_speech"]
        return prompt, schema, dict(zip(ids, keys))

    def apply(self, action):
        """-> the key the segment goes to, or "not_speech". ValueError for an answer that cannot
        be carried out; the schema leaves few of those (an assign without an id is one)."""
        kind = action.get("action")
        if kind == "not_speech":
            return "not_speech"
        text = " ".join((action.get("description") or "").split()[:DESC_WORDS])
        if kind == "create":
            if not text:
                raise ValueError("create without a description")
            key = "c%03d" % (len(self.desc) + 1)
            self.desc[key] = text
            return key
        key = action.get("id")
        if key not in self.desc:
            raise ValueError("no such character: %r" % key)
        if kind == "update":
            if text:
                self.desc[key] = text
        elif kind != "assign":
            raise ValueError("unknown action: %r" % kind)
        return key

    def take(self, i, said, back=None):
        """Carry out the answer to segment i. -> (the action as carried out, what the segment
        resolved to). Nothing is changed between the model's answer and the catalog except putting
        the catalog's own key in place of the id that was shown. An answer that cannot be carried
        out leaves the segment as not speech, with the reason in the action."""
        action = dict(said)
        if back and "id" in action:
            action["id"] = back.get(action["id"], action["id"])
        try:
            resolved = self.apply(action)
        except ValueError as exc:
            action, resolved = {"action": "not_speech", "error": str(exc)}, "not_speech"
        self.answers[i] = resolved
        if resolved != "not_speech":
            self.last_end[resolved] = self.book.spans[i][1]
        return action, resolved


#
# ----------------------------------------------------------------------- model
#

def fetch_model():
    """-> the model file, downloaded once into the cache folder. A download that was cut off is
    continued, and the finished file is checked against MODEL_SHA256 before it is used."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "speaker_annotation"
    path = cache / MODEL_URL.rsplit("/", 1)[1]
    if path.exists():
        return path
    cache.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    try:
        with urllib.request.urlopen(urllib.request.Request(
                MODEL_URL, headers={"Range": "bytes=%d-" % have}), timeout=60) as r:
            if r.status != 206:         # the server sends the whole file again
                have = 0
            total = have + int(r.headers["Content-Length"])
            with open(part, "ab" if have else "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
                    have += len(block)
                    sys.stderr.write("\rdownloading the model: %d/%d MB   " % (have >> 20, total >> 20))
            sys.stderr.write("\n")
    except urllib.error.HTTPError as exc:
        if exc.code != 416:             # 416: nothing after `have`, the file is already whole
            raise SystemExit("cannot download the model (HTTP %d) from %s\nName a local .gguf "
                             "file with --model or $SPEAKER_MODEL." % (exc.code, MODEL_URL))
    except OSError as exc:
        raise SystemExit("the download of the model stopped (%s); the same command continues it" % exc)
    sha = hashlib.sha256()
    with open(part, "rb") as f:
        while block := f.read(1 << 20):
            sha.update(block)
    if sha.hexdigest() != MODEL_SHA256:
        part.unlink()
        raise SystemExit("the downloaded model is not the expected file; it was deleted, the same "
                         "command downloads it again")
    part.rename(path)
    return path


def call(url, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def start_server(binary, model, log, extra):
    """llama-server with the model on a free port. -> (process, url)"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = "http://127.0.0.1:%d" % port
    # a llama.cpp build keeps its libraries beside the binary. --jinja: the model's own chat
    # template, which the request below needs for enable_thinking
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(
        [str(Path(binary).resolve().parent)] + [p for p in [os.environ.get("LD_LIBRARY_PATH")] if p]))
    cmd = [binary, "-m", str(model), "-ngl", "99", "--host", "127.0.0.1", "--port", str(port),
           "-c", str(CONTEXT), "-np", "1", "--jinja"] + extra.split()
    sys.stderr.write("starting llama-server with %s ...\n" % model.name)
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(900):
        if proc.poll() is not None:
            errors = [l for l in Path(log).read_text(errors="replace").splitlines() if "error" in l.lower()]
            raise SystemExit("\n".join(["llama-server (%s) stopped while starting -- see %s" % (binary, log)]
                                       + errors[:5]))
        try:
            if call(url + "/health", timeout=2).get("status") == "ok":
                return proc, url
        except (OSError, ValueError):
            pass
        time.sleep(1)
    proc.kill()
    raise SystemExit("llama-server did not come up in 15 minutes -- see %s" % log)


def ask(url, prompt, schema):
    """-> the model's answer as a dict, or None when five tries give nothing that parses.

    The request is the one the model was trained to answer: an empty system message (which is not
    the same prompt as none), no thinking, and the schema as the decoding grammar."""
    temps, lost = list(TEMPS), 0
    while temps:
        body = {
            "messages": [{"role": "system", "content": ""}, {"role": "user", "content": prompt}],
            "temperature": temps[0],
            "max_tokens": 200,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "action", "strict": True, "schema": schema}},
        }
        try:
            reply = call(url + "/v1/chat/completions", body, timeout=300)
            said = json.loads(reply["choices"][0]["message"]["content"])
            if isinstance(said, dict) and "action" in said:
                return said
        except urllib.error.HTTPError as exc:
            # the server is up and refuses what it was sent; it will refuse it again
            raise SystemExit("llama-server refused the request (HTTP %d): %s"
                             % (exc.code, exc.read()[:400].decode("utf-8", "replace")))
        except OSError as exc:
            # nothing came back: another temperature does not reach a process that is not
            # listening, so wait and ask the same thing again
            lost += 1
            if lost > 5:
                raise SystemExit("no answer from llama-server: %s" % exc)
            time.sleep(2 * lost)
            continue
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        temps.pop(0)                # the sampler: another path through the schema may parse
    return None


#
# ------------------------------------------------------------------------ main
#

def write_result(root, book, model, state):
    """speakers.json: the characters that hold a line, most lines first, and every segment with
    its speaker (null for quoted text that is not speech)."""
    lines = collections.Counter(k for k in state.answers.values() if k != "not_speech")
    characters = sorted(({"id": k, "description": d, "lines": lines[k]}
                         for k, d in state.desc.items() if lines[k]), key=lambda c: -c["lines"])
    segments = [{"i": i, "start": book.spans[i][0], "end": book.spans[i][1],
                 "speaker": None if k == "not_speech" else k} for i, k in sorted(state.answers.items())]
    rows = lambda items: ",\n".join("  " + json.dumps(x, ensure_ascii=False) for x in items)
    (root / "speakers.json").write_text(
        "{\n \"model\": %s,\n \"characters\": [\n%s\n ],\n \"segments\": [\n%s\n ]\n}\n"
        % (json.dumps(model), rows(characters), rows(segments)), encoding="utf-8")
    return len(characters)


def main():
    ap = argparse.ArgumentParser(
        description="Give every line of direct speech in a book a speaker. "
                    "Stop with ctrl-c at any time; the same command continues.")
    ap.add_argument("book", type=Path, help="an .epub or a text file")
    ap.add_argument("--model", type=Path, default=os.environ.get("SPEAKER_MODEL"),
                    help="a local .gguf file of the model, instead of the download ($SPEAKER_MODEL)")
    ap.add_argument("--out", type=Path, help="the folder to write (default: named after the book, in this directory)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N segments, as a check")
    ap.add_argument("--llama-server", default=os.environ.get("LLAMA_SERVER") or shutil.which("llama-server"),
                    help="the llama-server binary, if it is not the one on the PATH ($LLAMA_SERVER)")
    ap.add_argument("--server-args", default="",
                    help="more arguments for llama-server, as one string (\"-ngl 0\" runs on the CPU)")
    a = ap.parse_args()
    if not a.book.is_file():
        raise SystemExit("no such book: %s" % a.book)
    if a.model and not a.model.is_file():
        raise SystemExit("no model at %s" % a.model)
    if not a.llama_server or not Path(a.llama_server).is_file():
        raise SystemExit("no llama-server binary: put llama.cpp's on the PATH, or name it with "
                         "--llama-server or $LLAMA_SERVER")
    model = a.model or fetch_model()

    root = a.out or Path(re.sub(r"[^a-z0-9]+", "_", a.book.stem.lower()).strip("_") or "book")
    ingest(a.book, root)
    book = Book(root)
    total = min(a.limit or len(book.spans), len(book.spans))
    print("%s: %d segments of direct speech in %d words" % (root, len(book.spans), len(book.word_starts)),
          flush=True)

    # answers.jsonl is the whole state: the rows already there are carried out again through the
    # same take() as a live answer, so there is no second copy of the catalog that could disagree
    path = root / "answers.jsonl"
    state = Reading(book)
    for r in read_jsonl(path) if path.exists() else []:
        state.take(r["i"], r["action"])
    begun, server = len(state.answers), None
    try:
        if begun < total:
            server, url = start_server(a.llama_server, model, root / "llama-server.log", a.server_args)
        t0 = time.time()
        with open(path, "a", encoding="utf-8") as f:
            for i in range(begun, total):
                prompt, schema, back = state.prompt(i)
                t = time.time()
                said = ask(url, prompt, schema)
                action, resolved = state.take(
                    i, said or {"action": "not_speech", "error": "no answer that parses"}, back)
                f.write(json.dumps({"i": i, "said": said, "action": action, "resolved": resolved,
                                    "ms": int(1000 * (time.time() - t))}, ensure_ascii=False) + "\n")
                f.flush()
                rate = (i + 1 - begun) / (time.time() - t0)
                sys.stderr.write("\r%d/%d segments · catalog %d · %.1f/s · %.0f min left   "
                                 % (i + 1, total, len(state.desc), rate, (total - i - 1) / rate / 60))
        if server:
            sys.stderr.write("\n")
    except KeyboardInterrupt:
        sys.stderr.write("\nstopped; the same command continues from here\n")
        return 130
    finally:
        if server:
            server.terminate()
    characters = write_result(root, book, model.name, state)
    print("%d segments, %d characters -> %s" % (len(state.answers), characters, root / "speakers.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
