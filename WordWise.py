# WordWise: a language-learning app.
# Creater: Colton
# Date: 12/3/2026
"""
How it works:
  1. The user enters a Gemini API key, then picks a language and a topic.
  2. Gemini generates vocabulary words (the user picks how many), which are saved to SQLite.
  3. The user reviews the words as flashcards.
  4. Gemini writes a quiz (the user picks how many questions, and an optional timer); the user answers and submits it.
  5. Python (not Gemini) calculates the score, which is saved to SQLite.
  6. The user can open MY HISTORY to look back at saved words and scores.

The file is organized in these parts:
  - Settings (constants)
  - Gemini helpers      (talk to the API and clean up what comes back)
  - Scoring             (plain Python)
  - SQLite storage      (save and load data)
  - The Window class    (the tkinter user interface that ties it all together)
"""

import json
import os
import random
import sqlite3
import threading
from contextlib import closing
from datetime import datetime
from tkinter import *
from tkinter import messagebox, ttk

from google import genai
from google.genai import types

# ===============================================================
# Settings
# ===============================================================

# The Gemini model to use. If Google retires or renames it, change this line.
# The user types their API key into the window. Get a free key at
# https://aistudio.google.com/apikey. If the GEMINI_API_KEY environment
# variable is set, the key box is filled in automatically.
MODEL = "gemini-3.6-flash"

# The only languages and topics the user can choose from.
LANGUAGES = [
    "German",
    "Mandarin",
    "Hindi",
    "Spanish",
    "French",
    "Arabic",
    "Bengali",
    "Portuguese",
    "Russian",
]

TOPICS = [
    "Food",
    "Travel",
    "School",
    "Everyday Conversations",
]

MIN_QUESTIONS = 5               # the quiz must have at least this many usable questions
UNANSWERED = "<unanswered>"     # value of a multiple-choice question nobody has picked yet
PICK_PROMPT = "Select a meaning"  # placeholder text in the "match" dropdowns

# Limits for the number boxes next to the API key, as (lowest, highest).
WORD_LIMITS = (5, 20)                       # vocabulary words per set
QUESTION_LIMITS = (MIN_QUESTIONS, 20)       # quiz questions per quiz
TIMER_LIMITS = (1, 60)                      # quiz timer length in minutes
DEFAULT_WORDS = 10
DEFAULT_QUESTIONS = 6
DEFAULT_MINUTES = 5


# ===============================================================
# Gemini helpers
# ===============================================================

def ask_gemini_json(prompt, api_key):
    """Send a prompt to Gemini and return its reply parsed as JSON.

    Args:
        prompt: The instructions to send to the model.
        api_key: The user's Gemini API key.

    Returns:
        The reply converted from JSON text into Python lists and dictionaries.
    """
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        # Asking for JSON makes the reply easy for json.loads to read.
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(response.text)


def get_vocabulary(language, topic, api_key, count):
    """Ask Gemini for beginner vocabulary words about a topic.

    Args:
        language: The language to learn, e.g. "Spanish".
        topic: The topic of the words, e.g. "Food".
        api_key: The user's Gemini API key.
        count: How many words to ask for.

    Returns:
        A list of dictionaries (about `count` of them), each with the keys "word",
        "pronunciation" and "english".
    """
    prompt = (
        f"Generate {count} beginner-friendly {language} vocabulary words related to "
        f"the topic '{topic}'. Each word must have a different English meaning. "
        f"Return ONLY a JSON array of {count} objects, each with these keys: "
        f'"word" (written in {language}), "pronunciation" '
        f'(romanized/phonetic spelling for English speakers), and "english" '
        f"(the English meaning)."
    )
    return ask_gemini_json(prompt, api_key)


def split_question_counts(total):
    """Split a number of quiz questions across the three question types.

    Args:
        total: How many questions the quiz should have.

    Returns:
        A tuple (translation, fill_blank, match). Any leftover questions go to
        the first types, e.g. 5 -> (2, 2, 1) and 7 -> (3, 2, 2).
    """
    base, extra = divmod(total, 3)
    counts = [base, base, base]
    for i in range(extra):
        counts[i] += 1
    return tuple(counts)


def get_quiz(language, vocabulary, api_key, num_questions):
    """Ask Gemini to write a quiz from the vocabulary words, then clean it up.

    The quiz mixes three question types: translation, fill-in-the-blank
    sentences and word-meaning matching.

    Args:
        language: The language being learned.
        vocabulary: The list of word dictionaries from get_vocabulary().
        api_key: The user's Gemini API key.
        num_questions: How many questions the quiz should have.

    Returns:
        A cleaned list of question dictionaries (see clean_quiz), at most
        num_questions long.

    Raises:
        ValueError: If Gemini's reply has fewer than MIN_QUESTIONS usable questions.
    """
    # Send the words as JSON so Gemini can only use words the user has studied.
    word_list = json.dumps(vocabulary, ensure_ascii=False)
    # Share the questions out between the three types, and keep match questions
    # to at most 4 pairs (fewer if the word set is small).
    n_translation, n_fill, n_match = split_question_counts(num_questions)
    pair_count = min(4, len(vocabulary))
    prompt = f"""You are writing a quiz for a beginner learning {language}.
Use ONLY these vocabulary words (JSON): {word_list}

Write exactly {num_questions} questions:
- {n_translation} question(s) of type "translation": ask for the correct English meaning of one {language} word,
  or the correct {language} word for an English meaning. Give 4 options.
- {n_fill} question(s) of type "fill_blank": a short, simple {language} sentence with one word replaced by "____".
  The missing word must be one of the vocabulary words. Give 4 {language} options taken from the
  vocabulary words. Add a "hint" with the English translation of the full sentence.
- {n_match} question(s) of type "match": {pair_count} pairs, each a {language} word and its English meaning from the list.

Rules: every "answer" must exactly match one of its "options". Spell words exactly as given.
Use different words across the questions where possible.

Return ONLY JSON in this shape:
{{"questions": [
  {{"type": "translation", "question": "...", "options": ["...", "...", "...", "..."], "answer": "..."}},
  {{"type": "fill_blank", "question": "... ____ ...", "hint": "...", "options": ["...", "...", "...", "..."], "answer": "..."}},
  {{"type": "match", "question": "Match each word with its meaning.", "pairs": [{{"word": "...", "meaning": "..."}}]}}
]}}"""
    questions = clean_quiz(ask_gemini_json(prompt, api_key))
    return questions[:num_questions]  # drop any extras if Gemini wrote too many


def clean_quiz(data):
    """Keep only well-formed questions and shuffle the answer options.

    Gemini usually follows the requested format, but this makes sure a
    question with a missing answer or duplicate options can never break the quiz.

    Args:
        data: The parsed JSON from Gemini (a dict with a "questions" list).

    Returns:
        A list of question dictionaries in one of these shapes:
          {"type": "translation" or "fill_blank", "question": str, "hint": str,
           "options": [str, ...], "answer": str}
          {"type": "match", "question": str, "pairs": [{"word": str, "meaning": str}, ...]}

    Raises:
        ValueError: If fewer than MIN_QUESTIONS questions are usable.
    """
    # Accept either {"questions": [...]} or a bare list.
    raw_questions = data.get("questions", []) if isinstance(data, dict) else data
    if not isinstance(raw_questions, list):
        raw_questions = []

    questions = []
    for q in raw_questions:
        if not isinstance(q, dict):
            continue
        kind = q.get("type")
        text = str(q.get("question", "")).strip()

        if kind in ("translation", "fill_blank"):
            # Remove blanks and duplicate options, keeping their order.
            options = []
            for option in q.get("options", []):
                option = str(option).strip()
                if option and option not in options:
                    options.append(option)
            answer = str(q.get("answer", "")).strip()
            # Only keep the question if the right answer is really one of the options.
            if text and answer in options and len(options) >= 2:
                random.shuffle(options)  # so the right answer isn't always in the same spot
                questions.append({
                    "type": kind,
                    "question": text,
                    "hint": str(q.get("hint", "")).strip(),
                    "options": options,
                    "answer": answer,
                })

        elif kind == "match":
            # Each word and each meaning may appear only once, otherwise matching is ambiguous.
            pairs, words, meanings = [], set(), set()
            for pair in q.get("pairs", []):
                if not isinstance(pair, dict):
                    continue
                word = str(pair.get("word", "")).strip()
                meaning = str(pair.get("meaning", "")).strip()
                if word and meaning and word not in words and meaning not in meanings:
                    pairs.append({"word": word, "meaning": meaning})
                    words.add(word)
                    meanings.add(meaning)
            if len(pairs) >= 2:
                questions.append({
                    "type": "match",
                    "question": text or "Match each word with its meaning.",
                    "pairs": pairs,
                })

    if len(questions) < MIN_QUESTIONS:
        raise ValueError("Gemini's quiz didn't come back in the right format. Please try again.")
    return questions


# ===============================================================
# Scoring (plain Python, no Gemini involved)
# ===============================================================

def score_quiz(questions, answers):
    """Calculate the user's score.

    Multiple-choice questions are worth 1 point. Match questions are worth
    1 point for each correctly matched pair.

    Args:
        questions: The list of question dictionaries from clean_quiz().
        answers: One entry per question, in the same order. For a
            multiple-choice question it is the chosen option (or None if
            unanswered). For a match question it is a {word: chosen meaning}
            dictionary.

    Returns:
        A tuple (score, total, results). results is a list with one
        (points earned, points possible) tuple per question.
    """
    score = 0
    total = 0
    results = []
    for question, answer in zip(questions, answers):
        if question["type"] == "match":
            answer = answer or {}
            # Count the pairs where the chosen meaning is the right one.
            earned = sum(1 for pair in question["pairs"] if answer.get(pair["word"]) == pair["meaning"])
            possible = len(question["pairs"])
        else:
            earned = 1 if answer == question["answer"] else 0
            possible = 1
        score += earned
        total += possible
        results.append((earned, possible))
    return score, total, results


# ===============================================================
# SQLite storage (saved next to this script as vocabulary_quest.db)
#
#   sessions      one row per generated word set (language, topic, date)
#   words         the vocabulary words belonging to a session
#   quiz_results  every quiz score, linked to the session it was taken on
# ===============================================================

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocabulary_quest.db")


def connect():
    """Open a connection to the database file.

    Foreign keys are switched on (SQLite leaves them off by default) so a
    quiz result or word can never point at a session that doesn't exist.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def timestamp():
    """Return the current date and time as text, e.g. '2026-12-02 13:20'."""
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def init_db():
    """Create the database tables if they don't exist yet (safe to run every time)."""
    # "with closing(...) as conn, conn" closes the connection when done, and
    # the second "conn" saves (commits) the changes or undoes them on an error.
    with closing(connect()) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                language   TEXT NOT NULL,
                topic      TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS words (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id    INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                word          TEXT NOT NULL,
                pronunciation TEXT,
                english       TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS quiz_results (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                score      INTEGER NOT NULL,
                total      INTEGER NOT NULL,
                taken_at   TEXT NOT NULL
            );
            """
        )


def save_session(language, topic, words):
    """Save the chosen language, topic and generated words.

    Args:
        language: The language the user chose.
        topic: The topic the user chose.
        words: The list of word dictionaries from get_vocabulary().

    Returns:
        The new session's id, used later to attach quiz scores to it.
    """
    with closing(connect()) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO sessions (language, topic, created_at) VALUES (?, ?, ?)",
            (language, topic, timestamp()),
        )
        session_id = cursor.lastrowid
        # The ? placeholders keep Gemini's text from being treated as SQL code.
        conn.executemany(
            "INSERT INTO words (session_id, word, pronunciation, english) VALUES (?, ?, ?, ?)",
            [(session_id, str(w["word"]), str(w.get("pronunciation", "")), str(w["english"])) for w in words],
        )
    return session_id


def save_quiz_result(session_id, score, total):
    """Save one quiz score for a session.

    Args:
        session_id: The id returned by save_session().
        score: Points the user earned.
        total: Points that were possible.
    """
    with closing(connect()) as conn, conn:
        conn.execute(
            "INSERT INTO quiz_results (session_id, score, total, taken_at) VALUES (?, ?, ?, ?)",
            (session_id, score, total, timestamp()),
        )


def load_sessions():
    """Load every saved word set, newest first.

    Returns:
        A list of tuples: (id, date, language, topic, number of words,
        number of quizzes taken, best score as a percentage or None).
    """
    with closing(connect()) as conn:
        # The sub-queries count words and quizzes, and find the best score, for each session.
        # NULLIF avoids dividing by zero if a total were ever 0.
        return conn.execute(
            """
            SELECT s.id, s.created_at, s.language, s.topic,
                   (SELECT COUNT(*) FROM words w WHERE w.session_id = s.id),
                   (SELECT COUNT(*) FROM quiz_results q WHERE q.session_id = s.id),
                   (SELECT MAX(100.0 * q.score / NULLIF(q.total, 0))
                      FROM quiz_results q WHERE q.session_id = s.id)
              FROM sessions s
             ORDER BY s.id DESC
            """
        ).fetchall()


def load_words(session_id):
    """Load the words of one saved session.

    Returns:
        A list of (word, pronunciation, english) tuples.
    """
    with closing(connect()) as conn:
        return conn.execute(
            "SELECT word, pronunciation, english FROM words WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()


def load_results(session_id):
    """Load every quiz score of one saved session, oldest first.

    Returns:
        A list of (date taken, score, total) tuples.
    """
    with closing(connect()) as conn:
        return conn.execute(
            "SELECT taken_at, score, total FROM quiz_results WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()


# ===============================================================
# The app window
# ===============================================================

class Window:
    """The tkinter window that runs the whole app.

    The screen is built once in __init__. After that, the methods below show
    and hide parts of it as the user moves through the steps: choose a
    language and topic, review flashcards, take the quiz, view history.
    """

    def __init__(self):
        """Build every widget, set up the database and start the window loop."""
        self.window = Tk()
        self.window.title("Vocabulary Quest")

        # What the user has chosen and the words currently being studied.
        self.selected_language = None
        self.selected_topic = None
        self.vocabulary = []        # list of {"word", "pronunciation", "english"} dictionaries

        # The current quiz: the question dictionaries and the widgets holding the answers.
        self.questions = []
        self.quiz_inputs = []

        self.session_id = None      # database id of the word set being studied
        self.history_window = None  # the MY HISTORY window, if it's open

        # Quiz timer state
        self.quiz_minutes = None    # minutes allowed for the current quiz, or None for no timer
        self.time_left = 0          # seconds remaining on the countdown
        self.timer_job = None       # id of the pending window.after() call, so it can be cancelled
        self.quiz_submitted = False # guards against scoring the same quiz twice

        # ---- Step 0: Gemini API key ----
        Label(self.window, text="Enter your Gemini API key:").grid(row=0, column=0, sticky=W)

        key_frame = Frame(self.window)
        key_frame.grid(row=1, column=0, sticky=W)

        self.key_entry = Entry(key_frame, width=45, show="*")  # hide the key like a password
        self.key_entry.pack(side=LEFT)
        # Pre-fill the box if the key is already stored in an environment variable.
        self.key_entry.insert(0, os.environ.get("GEMINI_API_KEY", ""))

        self.show_key = BooleanVar(value=False)
        Checkbutton(key_frame, text="Show", variable=self.show_key, command=self.toggle_key).pack(side=LEFT)

        Label(
            self.window,
            text="Get a free key at aistudio.google.com/apikey",
            fg="gray",
        ).grid(row=2, column=0, sticky=W, pady=(0, 10))

        # ---- Settings (to the right of the API key): word count, question count, timer ----
        settings_frame = Frame(self.window)
        settings_frame.grid(row=0, column=1, rowspan=3, sticky=NW, padx=(20, 0))

        Label(settings_frame, text="Vocabulary words:").grid(row=0, column=0, sticky=W)
        self.word_count = StringVar(value=str(DEFAULT_WORDS))
        Spinbox(
            settings_frame, from_=WORD_LIMITS[0], to=WORD_LIMITS[1], textvariable=self.word_count, width=5
        ).grid(row=0, column=1, sticky=W, padx=(6, 0))

        Label(settings_frame, text="Quiz questions:").grid(row=1, column=0, sticky=W)
        self.question_count = StringVar(value=str(DEFAULT_QUESTIONS))
        Spinbox(
            settings_frame, from_=QUESTION_LIMITS[0], to=QUESTION_LIMITS[1], textvariable=self.question_count, width=5
        ).grid(row=1, column=1, sticky=W, padx=(6, 0))

        # The timer length box stays greyed out until the checkbox is ticked.
        self.use_timer = BooleanVar(value=False)
        Checkbutton(
            settings_frame, text="Timer (minutes):", variable=self.use_timer, command=self.toggle_timer_box
        ).grid(row=2, column=0, sticky=W)
        self.timer_minutes = StringVar(value=str(DEFAULT_MINUTES))
        self.timer_box = Spinbox(
            settings_frame, from_=TIMER_LIMITS[0], to=TIMER_LIMITS[1], textvariable=self.timer_minutes,
            width=5, state="disabled",
        )
        self.timer_box.grid(row=2, column=1, sticky=W, padx=(6, 0))

        # ---- Step 1: choose a language ----
        Label(self.window, text="Which language do you want to learn?").grid(row=3, column=0, sticky=W)

        # state="readonly" means the user can only pick from the list, not type their own.
        self.language_choice = StringVar()
        self.language_box = ttk.Combobox(
            self.window,
            textvariable=self.language_choice,
            values=LANGUAGES,
            state="readonly",
            width=25,
        )
        self.language_box.set("Select a language")
        self.language_box.grid(row=4, column=0, sticky=W)

        self.language_button = Button(self.window, text="SUBMIT", width=6, command=self.handle_language)
        self.language_button.grid(row=5, column=0, sticky=W)

        # ---- Step 2: choose a topic (created now, shown after a language is picked) ----
        self.topic_label = Label(self.window, text="Pick a topic:")

        self.topic_choice = StringVar()
        self.topic_box = ttk.Combobox(
            self.window,
            textvariable=self.topic_choice,
            values=TOPICS,
            state="readonly",
            width=25,
        )
        self.topic_box.set("Select a topic")

        self.topic_button = Button(self.window, text="SUBMIT", width=6, command=self.handle_topic)

        # ---- Message area ----
        Button(self.window, text="MY HISTORY", command=self.open_history).grid(
            row=9, column=0, sticky=W, pady=(6, 0)
        )

        # The text box where the app talks to the user.
        self.output = Text(self.window, width=75, height=8, wrap=WORD)
        self.output.grid(row=10, column=0, columnspan=2, sticky=W)

        # Create the database tables. If that fails, the app still works, it just can't save.
        try:
            init_db()
        except Exception as error:
            self.output.insert(END, f"Warning: couldn't open the save file, so progress won't be saved.\n{error}\n")

        # ---- Buttons shown after the words arrive ----
        self.action_frame = Frame(self.window, pady=8)
        self.review_button = Button(self.action_frame, text="REVIEW WORDS", command=self.start_review)
        self.review_button.pack(side=LEFT, padx=(0, 6))
        self.quiz_button = Button(self.action_frame, text="TAKE QUIZ", command=self.request_quiz)
        self.quiz_button.pack(side=LEFT)
        # Shows the countdown while a timed quiz is running (empty otherwise).
        self.timer_label = Label(self.action_frame, text="", font=("Arial", 12, "bold"), fg="red")
        self.timer_label.pack(side=LEFT, padx=(16, 0))

        # ---- Step 3: review flashcards ----
        self.review_frame = Frame(self.window, pady=10, padx=10, relief=GROOVE, borderwidth=2)

        self.card_counter_label = Label(self.review_frame, text="", fg="gray")
        self.card_counter_label.grid(row=0, column=0, columnspan=3, sticky=W)

        self.card_word_label = Label(self.review_frame, text="", font=("Arial", 22, "bold"))
        self.card_word_label.grid(row=1, column=0, columnspan=3, pady=(8, 0))

        self.card_pronunciation_label = Label(self.review_frame, text="", font=("Arial", 12, "italic"), fg="gray")
        self.card_pronunciation_label.grid(row=2, column=0, columnspan=3)

        self.card_meaning_label = Label(self.review_frame, text="", font=("Arial", 16), fg="#1a6e1a")
        self.card_meaning_label.grid(row=3, column=0, columnspan=3, pady=(8, 8))

        Button(self.review_frame, text="< PREVIOUS", width=10, command=self.previous_card).grid(row=4, column=0, padx=4)
        self.flip_button = Button(self.review_frame, text="SHOW MEANING", width=14, command=self.flip_card)
        self.flip_button.grid(row=4, column=1, padx=4)
        Button(self.review_frame, text="NEXT >", width=10, command=self.next_card).grid(row=4, column=2, padx=4)

        self.card_index = 0         # which flashcard is showing
        self.card_flipped = False   # True while the meaning is visible

        # ---- Step 4: the quiz (a scrollable area, since it holds all questions at once) ----
        # tkinter frames can't scroll by themselves, so the questions go inside a
        # frame that sits on a Canvas, and the Canvas gets the scrollbar.
        self.quiz_container = Frame(self.window, relief=GROOVE, borderwidth=2)
        self.quiz_canvas = Canvas(self.quiz_container, width=580, height=340, highlightthickness=0)
        quiz_scrollbar = Scrollbar(self.quiz_container, orient=VERTICAL, command=self.quiz_canvas.yview)
        self.quiz_canvas.configure(yscrollcommand=quiz_scrollbar.set)
        self.quiz_canvas.pack(side=LEFT, fill=BOTH, expand=True)
        quiz_scrollbar.pack(side=RIGHT, fill=Y)

        self.quiz_inner = Frame(self.quiz_canvas, padx=10, pady=10)
        self.quiz_canvas.create_window((0, 0), window=self.quiz_inner, anchor=NW)
        # Whenever the questions change size, update how far the canvas can scroll.
        self.quiz_inner.bind(
            "<Configure>",
            lambda event: self.quiz_canvas.configure(scrollregion=self.quiz_canvas.bbox("all")),
        )

        # Scroll the quiz with the mouse wheel while the pointer is over it
        self.quiz_canvas.bind("<Enter>", lambda event: self.bind_mousewheel(True))
        self.quiz_canvas.bind("<Leave>", lambda event: self.bind_mousewheel(False))

        # Hand control to tkinter; the program waits here for clicks until the window closes.
        self.window.mainloop()

    # ---------------- API key ----------------

    def toggle_key(self):
        """Show or hide the API key as the user ticks the Show checkbox."""
        self.key_entry.config(show="" if self.show_key.get() else "*")

    def read_api_key(self):
        """Return the key from the key box, or None (with a message) if it's empty."""
        api_key = self.key_entry.get().strip()
        if not api_key:
            self.output.insert(END, "Please enter your Gemini API key at the top first.\n")
            self.output.see(END)
            return None
        return api_key

    # ---------------- Settings boxes and quiz timer ----------------

    def toggle_timer_box(self):
        """Enable the timer-minutes box only while the Timer checkbox is ticked."""
        self.timer_box.config(state="normal" if self.use_timer.get() else "disabled")

    def read_number(self, name, variable, low, high):
        """Read a whole number from one of the settings boxes.

        Args:
            name: What the box is for, used in the error message.
            variable: The StringVar holding the box's text.
            low: The smallest allowed value.
            high: The largest allowed value.

        Returns:
            The number, or None (after showing a message) if the box doesn't
            hold a whole number between low and high.
        """
        try:
            value = int(variable.get().strip())
        except ValueError:
            value = None  # the user typed something that isn't a whole number
        if value is None or not low <= value <= high:
            self.output.insert(END, f"{name}: please enter a whole number from {low} to {high}.\n")
            self.output.see(END)
            return None
        return value

    def start_timer(self):
        """Start the quiz countdown, if the user asked for a timer."""
        self.stop_timer()
        if self.quiz_minutes:
            self.time_left = self.quiz_minutes * 60
            self.tick()

    def tick(self):
        """Update the countdown label, then run again one second later.

        When the time reaches zero, the quiz is submitted automatically.
        """
        minutes, seconds = divmod(self.time_left, 60)
        # The label turns red for the last 10 seconds.
        self.timer_label.config(text=f"Time left: {minutes}:{seconds:02d}", fg="red" if self.time_left <= 10 else "black")
        if self.time_left <= 0:
            self.timer_job = None
            self.submit_quiz(time_up=True)
            return
        self.time_left -= 1
        self.timer_job = self.window.after(1000, self.tick)

    def stop_timer(self, time_up=False):
        """Cancel the countdown and clear the label (or show "Time's up!")."""
        if self.timer_job is not None:
            self.window.after_cancel(self.timer_job)
            self.timer_job = None
        self.timer_label.config(text="Time's up!" if time_up else "", fg="red")

    # ---------------- Language and topic ----------------

    def handle_language(self):
        """Run when the user submits a language: remember it and reveal the topic step."""
        language = self.language_choice.get()
        if language in LANGUAGES:
            self.selected_language = language
            self.output.insert(END, "Great choice! You're going to learn " + language + ".\n")

            # Lock the language choice and show the topic step
            self.language_box.config(state="disabled")
            self.language_button.config(state="disabled")
            # The topic step appears to the right of the language step (same rows, next column).
            self.topic_label.grid(row=3, column=1, sticky=W, padx=(20, 0))
            self.topic_box.grid(row=4, column=1, sticky=W, padx=(20, 0))
            self.topic_button.grid(row=5, column=1, sticky=W, padx=(20, 0))
        else:
            # The box still shows its "Select a language" placeholder.
            self.output.insert(END, "Please pick a language from the list.\n")

    def handle_topic(self):
        """Run when the user submits a topic: ask Gemini for the vocabulary words."""
        topic = self.topic_choice.get()
        if topic not in TOPICS:
            self.output.insert(END, "Please pick a topic from the list.\n")
            return

        # Read the key here, on the main thread (tkinter widgets aren't thread-safe)
        api_key = self.read_api_key()
        if not api_key:
            return

        # Check the "Vocabulary words" box before doing anything else.
        word_count = self.read_number("Vocabulary words", self.word_count, *WORD_LIMITS)
        if word_count is None:
            return
        self.stop_timer()  # a quiz still on screen from before is about to be hidden

        # The language box is the source of truth (a saved set loaded from history may have changed it)
        self.selected_language = self.language_choice.get()
        self.selected_topic = topic
        self.topic_button.config(state="disabled")  # stop double-clicks while waiting
        # Hide anything left over from a previous round.
        self.action_frame.grid_remove()
        self.review_frame.grid_remove()
        self.quiz_container.grid_remove()
        self.output.delete("1.0", END)
        self.output.insert(
            END,
            "Let's learn " + self.selected_language + " words about " + topic.lower()
            + "!\nAsking Gemini for vocabulary...\n",
        )

        # Call Gemini on a background thread so the window doesn't freeze
        threading.Thread(target=self.fetch_vocabulary, args=(api_key, word_count), daemon=True).start()

    # ---------------- Vocabulary from Gemini ----------------

    def fetch_vocabulary(self, api_key, word_count):
        """Background thread: get the words from Gemini and hand them to the window.

        tkinter is not thread-safe, so this thread never touches a widget
        directly. window.after(0, ...) asks the main thread to do it instead.
        """
        try:
            words = get_vocabulary(self.selected_language, self.selected_topic, api_key, word_count)
            self.window.after(0, self.show_vocabulary, words)
        except Exception as error:
            self.window.after(0, self.show_error, error)

    def show_vocabulary(self, words):
        """Save the new word set to the database, then start the flashcard review."""
        self.vocabulary = words
        self.topic_button.config(state="normal")
        self.action_frame.grid(row=11, column=0, sticky=W)

        # Save the language, topic and words to the database
        try:
            self.session_id = save_session(self.selected_language, self.selected_topic, words)
            saved_note = "\nThis word set was saved. Press MY HISTORY any time to see it again.\n"
        except Exception as error:
            self.session_id = None
            saved_note = f"\nCouldn't save this word set: {error}\n"

        self.start_review()
        # start_review clears the text box, so the save message is added afterwards.
        self.output.insert(END, saved_note)

    def show_error(self, error):
        """Show a Gemini or network error in the text box and re-enable the buttons."""
        message = str(error)
        if "API_KEY_INVALID" in message or "API key not valid" in message:
            message = "That API key doesn't look valid. Check it and try again."
        self.output.insert(END, "Sorry, something went wrong talking to Gemini:\n" + message + "\n")
        self.output.see(END)
        self.topic_button.config(state="normal")
        self.set_action_buttons("normal")

    def set_action_buttons(self, state):
        """Enable ("normal") or disable ("disabled") the REVIEW WORDS and TAKE QUIZ buttons."""
        self.review_button.config(state=state)
        self.quiz_button.config(state=state)

    # ---------------- Review flashcards ----------------

    def start_review(self):
        """Hide the quiz and show the flashcards, starting from the first card."""
        self.stop_timer()  # leaving a timed quiz cancels its countdown
        self.quiz_container.grid_remove()
        self.output.delete("1.0", END)
        self.output.insert(
            END,
            f"Review time! You have {len(self.vocabulary)} {self.selected_language} words about "
            f"{self.selected_topic.lower()}.\n\n"
            "Try to guess each meaning, then press SHOW MEANING to check.\n"
            "Use PREVIOUS and NEXT to move between cards.\n"
            "When you feel ready, press TAKE QUIZ to test yourself.\n",
        )
        self.card_index = 0
        self.review_frame.grid(row=12, column=0, columnspan=2, sticky=W + E, pady=(4, 0))
        self.show_card()

    def show_card(self):
        """Display the current flashcard with its meaning hidden."""
        item = self.vocabulary[self.card_index]
        self.card_flipped = False
        self.card_counter_label.config(text=f"Card {self.card_index + 1} of {len(self.vocabulary)}")
        self.card_word_label.config(text=item["word"])
        self.card_pronunciation_label.config(text=item["pronunciation"])
        self.card_meaning_label.config(text="?")
        self.flip_button.config(text="SHOW MEANING")

    def flip_card(self):
        """Toggle between showing and hiding the English meaning."""
        item = self.vocabulary[self.card_index]
        self.card_flipped = not self.card_flipped
        if self.card_flipped:
            self.card_meaning_label.config(text=item["english"])
            self.flip_button.config(text="HIDE MEANING")
        else:
            self.card_meaning_label.config(text="?")
            self.flip_button.config(text="SHOW MEANING")

    def next_card(self):
        """Go to the next flashcard."""
        # The % (remainder) makes the deck loop: after the last card comes the first.
        self.card_index = (self.card_index + 1) % len(self.vocabulary)
        self.show_card()

    def previous_card(self):
        """Go to the previous flashcard (the first card wraps around to the last)."""
        self.card_index = (self.card_index - 1) % len(self.vocabulary)
        self.show_card()

    # ---------------- Quiz from Gemini ----------------

    def request_quiz(self):
        """Run when the user presses TAKE QUIZ: ask Gemini to write a quiz."""
        api_key = self.read_api_key()
        if not api_key:
            return

        # Check the "Quiz questions" and timer boxes before asking Gemini.
        num_questions = self.read_number("Quiz questions", self.question_count, *QUESTION_LIMITS)
        if num_questions is None:
            return
        minutes = None
        if self.use_timer.get():
            minutes = self.read_number("Timer minutes", self.timer_minutes, *TIMER_LIMITS)
            if minutes is None:
                return
        self.quiz_minutes = minutes  # None means "no timer"
        self.stop_timer()

        # Hide the flashcards and any old quiz, and lock the buttons while waiting.
        self.review_frame.grid_remove()
        self.quiz_container.grid_remove()
        self.set_action_buttons("disabled")
        self.topic_button.config(state="disabled")
        self.output.delete("1.0", END)
        self.output.insert(END, "Gemini is writing your quiz...\n")

        threading.Thread(target=self.fetch_quiz, args=(api_key, num_questions), daemon=True).start()

    def fetch_quiz(self, api_key, num_questions):
        """Background thread: get the quiz from Gemini and hand it to the window."""
        try:
            questions = get_quiz(self.selected_language, self.vocabulary, api_key, num_questions)
            self.window.after(0, self.show_quiz, questions)
        except Exception as error:
            self.window.after(0, self.show_error, error)

    def show_quiz(self, questions):
        """Build the quiz screen from the list of question dictionaries."""
        self.questions = questions
        self.quiz_inputs = []
        self.quiz_submitted = False
        self.topic_button.config(state="normal")
        self.set_action_buttons("normal")

        self.output.delete("1.0", END)
        self.output.insert(
            END,
            f"Your quiz has {len(questions)} questions. Answer them all, then press SUBMIT ANSWERS.\n"
            "Matching questions are worth 1 point per correct pair.\n"
            + (f"You have {self.quiz_minutes} minute(s). The quiz submits itself when time runs out.\n"
               if self.quiz_minutes else ""),
        )

        # Clear any old quiz
        for child in self.quiz_inner.winfo_children():
            child.destroy()

        # The score label starts empty and is filled in after the user submits.
        self.score_label = Label(self.quiz_inner, text="", font=("Arial", 14, "bold"))
        self.score_label.pack(anchor=W)

        # Draw each question and keep the widgets that hold its answer.
        for number, question in enumerate(questions, start=1):
            self.quiz_inputs.append(self.add_question(number, question))

        self.submit_button = Button(
            self.quiz_inner, text="SUBMIT ANSWERS", font=("Arial", 11, "bold"), command=self.submit_quiz
        )
        self.submit_button.pack(anchor=W, pady=(12, 0))

        self.quiz_container.grid(row=12, column=0, columnspan=2, sticky=W + E, pady=(4, 0))
        self.quiz_canvas.yview_moveto(0)  # scroll back to the top
        self.start_timer()  # does nothing unless the user ticked the Timer box

    def add_question(self, number, question):
        """Draw one question in the quiz area and return the widgets that hold its answer.

        Args:
            number: The question number shown to the user (starting at 1).
            question: A question dictionary from clean_quiz().

        Returns:
            A dictionary of the widgets for this question: "widgets" (everything
            to disable after submitting), "feedback" (the label for the result),
            and either "var"/"buttons" (multiple choice) or "boxes" (matching).
        """
        block = Frame(self.quiz_inner, pady=8)
        block.pack(anchor=W, fill=X)

        Label(
            block, text=f"{number}. {question['question']}", font=("Arial", 12, "bold"),
            wraplength=540, justify=LEFT,
        ).pack(anchor=W)

        # Fill-in-the-blank questions include an English hint.
        if question.get("hint"):
            Label(block, text="Hint: " + question["hint"], fg="gray", font=("Arial", 10, "italic"),
                  wraplength=540, justify=LEFT).pack(anchor=W)

        entry = {"widgets": []}

        if question["type"] == "match":
            # One row per word, each with a dropdown of all the (shuffled) meanings.
            meanings = [pair["meaning"] for pair in question["pairs"]]
            random.shuffle(meanings)
            entry["boxes"] = {}
            for pair in question["pairs"]:
                row = Frame(block)
                row.pack(anchor=W, pady=2)
                Label(row, text=pair["word"], width=18, anchor=W, font=("Arial", 11)).pack(side=LEFT)
                box = ttk.Combobox(row, values=meanings, state="readonly", width=28)
                box.set(PICK_PROMPT)
                box.pack(side=LEFT)
                entry["boxes"][pair["word"]] = box
                entry["widgets"].append(box)
        else:
            # Multiple choice: radio buttons that all share one variable, so only one can be picked.
            entry["var"] = StringVar(value=UNANSWERED)
            entry["buttons"] = {}
            for option in question["options"]:
                button = Radiobutton(block, text=option, value=option, variable=entry["var"],
                                     anchor=W, font=("Arial", 11))
                button.pack(anchor=W, padx=12)
                entry["buttons"][option] = button
                entry["widgets"].append(button)

        # Empty for now; shows the correct answer after the quiz is submitted.
        entry["feedback"] = Label(block, text="", justify=LEFT, wraplength=540, font=("Arial", 10, "bold"))
        entry["feedback"].pack(anchor=W, pady=(4, 0))
        return entry

    def collect_answers(self):
        """Read what the user picked for every question.

        Returns:
            A list in question order: the chosen option (or None) for multiple
            choice, or a {word: meaning} dictionary of the matches made so far.
        """
        answers = []
        for question, entry in zip(self.questions, self.quiz_inputs):
            if question["type"] == "match":
                # Skip dropdowns still showing the placeholder text.
                answers.append({
                    word: box.get() for word, box in entry["boxes"].items() if box.get() != PICK_PROMPT
                })
            else:
                choice = entry["var"].get()
                answers.append(None if choice == UNANSWERED else choice)
        return answers

    def count_unanswered(self, answers):
        """Count the questions that aren't fully answered.

        Args:
            answers: The list returned by collect_answers().
        """
        missing = 0
        for question, answer in zip(self.questions, answers):
            if question["type"] == "match":
                # A match question is unfinished if any word is still unmatched.
                if len(answer) < len(question["pairs"]):
                    missing += 1
            elif answer is None:
                missing += 1
        return missing

    def submit_quiz(self, time_up=False):
        """Score the quiz, save the score, and show the correct answers.

        Args:
            time_up: True when the timer ran out. The quiz is then submitted
                as it stands, without asking about unanswered questions.
        """
        if self.quiz_submitted:
            return
        answers = self.collect_answers()

        # Warn the user about unfinished questions and let them go back.
        missing = self.count_unanswered(answers)
        if not time_up and missing and not messagebox.askyesno(
            "Unanswered questions",
            f"You haven't finished {missing} question(s). Submit anyway?",
        ):
            return
        # The timer may have run out while the question above was open.
        if self.quiz_submitted:
            return
        self.quiz_submitted = True
        self.stop_timer(time_up=time_up)

        # Python does the scoring, then the score is saved to the database.
        score, total, results = score_quiz(self.questions, answers)
        save_error = self.save_result(score, total)

        # Show the correct answer under every question
        for question, answer, entry, (earned, possible) in zip(self.questions, answers, self.quiz_inputs, results):
            # Lock every control so the answers can't be changed after submitting.
            for widget in entry["widgets"]:
                widget.config(state="disabled")

            if question["type"] == "match":
                lines = [f"{earned} of {possible} matched correctly."]
                for pair in question["pairs"]:
                    chosen = answer.get(pair["word"])
                    mark = "✓" if chosen == pair["meaning"] else "✗"
                    lines.append(f"{mark} {pair['word']} = {pair['meaning']}")
                # Green = all right, orange = some right, red = none right.
                color = "green" if earned == possible else "#b36b00" if earned else "red"
                entry["feedback"].config(text="\n".join(lines), fg=color)
            else:
                correct_option = question["answer"]
                # Colour the right option green (and the user's wrong pick red).
                entry["buttons"][correct_option].config(disabledforeground="green")
                if earned:
                    entry["feedback"].config(text="✓ Correct!", fg="green")
                else:
                    if answer is not None:
                        entry["buttons"][answer].config(disabledforeground="red")
                    you_said = answer if answer is not None else "(no answer)"
                    entry["feedback"].config(
                        text=f"✗ You answered: {you_said}\n   Correct answer: {correct_option}", fg="red"
                    )

        # Show the final score at the top of the quiz.
        percent = round(score / total * 100) if total else 0
        self.score_label.config(text=f"Final score: {score} / {total}  ({percent}%)")
        self.submit_button.pack_forget()
        self.quiz_canvas.yview_moveto(0)

        # Summarize in the text box with a message to match the score.
        self.output.delete("1.0", END)
        if time_up:
            self.output.insert(END, "Time's up! Your answers were submitted automatically.\n\n")
        self.output.insert(END, f"Quiz complete! You scored {score} out of {total} ({percent}%).\n")
        if score == total:
            self.output.insert(END, "Perfect score! You've mastered these words.\n")
        elif percent >= 70:
            self.output.insert(END, "Nice work! Scroll through the quiz to see what you missed.\n")
        else:
            self.output.insert(END, "Keep practicing. Review the words and try again!\n")
        if save_error:
            self.output.insert(END, f"\nCouldn't save your score: {save_error}\n")
        else:
            self.output.insert(END, "\nYour score was saved to your history.\n")
        self.output.insert(
            END, "\nPress REVIEW WORDS to study, TAKE QUIZ for a new quiz, or pick a new topic.\n"
        )

    def save_result(self, score, total):
        """Save the quiz score. Returns None on success, or an error message."""
        if self.session_id is None:
            return "this word set isn't in the database."
        try:
            save_quiz_result(self.session_id, score, total)
        except Exception as error:
            return str(error)
        return None

    # ---------------- Saved history ----------------

    def open_history(self):
        """Open (or refresh) the window that lists saved word sets and quiz scores."""
        # If the window is already open, just bring it to the front with fresh data.
        if self.history_window is not None and self.history_window.winfo_exists():
            self.history_window.lift()
            self.refresh_history()
            return

        win = Toplevel(self.window)  # a second window on top of the main one
        win.title("My Saved Vocabulary and Quiz Results")
        self.history_window = win

        # The table's columns: key -> (heading text, width in pixels).
        columns = {
            "date": ("Date", 120),
            "language": ("Language", 90),
            "topic": ("Topic", 160),
            "words": ("Words", 55),
            "quizzes": ("Quizzes", 60),
            "best": ("Best score", 80),
        }
        self.history_tree = ttk.Treeview(
            win, columns=list(columns), show="headings", height=7, selectmode="browse"
        )
        for key, (heading, width) in columns.items():
            self.history_tree.heading(key, text=heading)
            self.history_tree.column(key, width=width, anchor=W)
        self.history_tree.grid(row=0, column=0, sticky=NSEW, padx=(8, 0), pady=(8, 0))

        scrollbar = Scrollbar(win, orient=VERTICAL, command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=0, column=1, sticky=NS, padx=(0, 8), pady=(8, 0))
        # Clicking a row shows that set's words and scores underneath.
        self.history_tree.bind("<<TreeviewSelect>>", self.show_history_details)

        # Read-only box for the details (it's switched to "normal" only while text is being changed).
        self.history_details = Text(win, width=80, height=15, wrap=WORD, state="disabled")
        self.history_details.grid(row=1, column=0, columnspan=2, sticky=NSEW, padx=8, pady=8)

        buttons = Frame(win)
        buttons.grid(row=2, column=0, columnspan=2, sticky=W, padx=8, pady=(0, 8))
        self.study_button = Button(buttons, text="STUDY THIS SET", state="disabled", command=self.study_selected)
        self.study_button.pack(side=LEFT, padx=(0, 6))
        Button(buttons, text="CLOSE", command=win.destroy).pack(side=LEFT)

        # Let the table and details box grow when the window is resized.
        win.columnconfigure(0, weight=1)
        win.rowconfigure(1, weight=1)
        self.refresh_history()

    def set_history_details(self, text):
        """Replace the text in the history details box."""
        self.history_details.config(state="normal")
        self.history_details.delete("1.0", END)
        self.history_details.insert(END, text)
        self.history_details.config(state="disabled")

    def refresh_history(self):
        """Reload the saved word sets from the database into the history table."""
        self.history_tree.delete(*self.history_tree.get_children())
        self.study_button.config(state="disabled")

        try:
            sessions = load_sessions()
        except Exception as error:
            self.set_history_details(f"Couldn't read the saved history:\n{error}")
            return

        for session_id, created_at, language, topic, word_count, quiz_count, best in sessions:
            best_text = f"{round(best)}%" if best is not None else "-"  # "-" if no quiz taken yet
            # The row's id is the database session id, so we can find it again when it's clicked.
            self.history_tree.insert(
                "", END, iid=str(session_id),
                values=(created_at, language, topic, word_count, quiz_count, best_text),
            )

        if sessions:
            self.set_history_details("Select a row above to see its vocabulary and quiz scores.")
        else:
            self.set_history_details(
                "Nothing saved yet. Pick a language and topic to generate your first word set."
            )

    def show_history_details(self, event=None):
        """Show the words and quiz scores of the row the user clicked."""
        selection = self.history_tree.selection()
        if not selection:
            return
        session_id = int(selection[0])
        date, language, topic = self.history_tree.item(selection[0], "values")[:3]

        try:
            words = load_words(session_id)
            results = load_results(session_id)
        except Exception as error:
            self.set_history_details(f"Couldn't read this set:\n{error}")
            return

        # Build the text line by line, then show it all at once.
        lines = [f"{language} - {topic}   (saved {date})", "", "Vocabulary:"]
        for number, (word, pronunciation, english) in enumerate(words, start=1):
            lines.append(f"  {number}. {word} ({pronunciation}) - {english}")

        lines += ["", "Quiz results:"]
        if results:
            for taken_at, score, total in results:
                percent = round(score / total * 100) if total else 0
                lines.append(f"  {taken_at}   {score} / {total}  ({percent}%)")
        else:
            lines.append("  No quiz taken yet.")

        self.set_history_details("\n".join(lines))
        self.study_button.config(state="normal")

    def study_selected(self):
        """Load the selected saved set into the main window so it can be reviewed and quizzed again."""
        selection = self.history_tree.selection()
        if not selection:
            return
        session_id = int(selection[0])
        language, topic = self.history_tree.item(selection[0], "values")[1:3]

        try:
            rows = load_words(session_id)
        except Exception as error:
            self.set_history_details(f"Couldn't read this set:\n{error}")
            return
        if not rows:
            self.set_history_details("This saved set has no words.")
            return

        # Make this saved set the current one. New quiz scores will be saved to it.
        self.selected_language = language
        self.selected_topic = topic
        self.session_id = session_id
        # Turn the database rows back into the same dictionaries Gemini originally returned.
        self.vocabulary = [{"word": w, "pronunciation": p, "english": e} for w, p, e in rows]

        self.history_window.destroy()
        self.quiz_container.grid_remove()
        self.set_action_buttons("normal")
        self.action_frame.grid(row=11, column=0, sticky=W)
        self.start_review()
        self.output.insert(END, f"\n(Loaded your saved {language} set about {topic.lower()}.)\n")
        self.window.lift()

    # ---------------- Mouse-wheel scrolling for the quiz ----------------

    def bind_mousewheel(self, active):
        """Turn mouse-wheel scrolling on (when the pointer enters the quiz) or off (when it leaves).

        The wheel is only bound while the pointer is over the quiz, so it
        doesn't scroll the quiz while the user is using something else.
        """
        if active:
            self.quiz_canvas.bind_all("<MouseWheel>", self.on_mousewheel)   # Windows and Mac
            self.quiz_canvas.bind_all("<Button-4>", self.on_mousewheel)     # Linux scroll up
            self.quiz_canvas.bind_all("<Button-5>", self.on_mousewheel)     # Linux scroll down
        else:
            self.quiz_canvas.unbind_all("<MouseWheel>")
            self.quiz_canvas.unbind_all("<Button-4>")
            self.quiz_canvas.unbind_all("<Button-5>")

    def on_mousewheel(self, event):
        """Scroll the quiz up or down by one step for each wheel movement."""
        # Linux reports button 4 for "up"; Windows and Mac use a positive delta.
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            self.quiz_canvas.yview_scroll(-1, "units")
        else:
            self.quiz_canvas.yview_scroll(1, "units")


if __name__ == "__main__":
    # Creating the window builds the screen and starts the app.
    main_window = Window()