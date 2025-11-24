# ------------------------------
# SIMPLE NLP PROGRAM USING NLTK (FULL NAMES NER)
# ------------------------------

# Import necessary NLTK libraries
import nltk
from nltk.tokenize import TreebankWordTokenizer  # For splitting sentences into words (tokens)
from nltk.tag import UnigramTagger, DefaultTagger  # For tagging words with parts of speech (POS)

# ------------------------------
# Step 1: Input Text
# ------------------------------
# This is the text we want to process using NLP
text = "Robot One works at IT company in San Francisco. He loves programming in Python."

# ------------------------------
# Step 2: Tokenization
# ------------------------------
# Tokenization means splitting the text into individual words and punctuation
tokenizer = TreebankWordTokenizer()  # Treebank tokenizer is safe and simple
tokens = tokenizer.tokenize(text)  # Apply tokenizer to the text

print("Tokens:")  # Display the list of words and punctuation
print(tokens)
print()  # Blank line for readability

# ------------------------------
# Step 3: Part-of-Speech (POS) Tagging
# ------------------------------
# POS tagging assigns a "part of speech" (noun, verb, adjective, etc.) to each word
# We use a simple offline-safe approach to avoid extra downloads

# DefaultTagger: tags every word as 'NN' (noun) if no other info is available
default_tagger = DefaultTagger('NN')

# Check if the Brown corpus is available (used for training our POS tagger)
try:
    nltk.data.find('corpora/brown')
except LookupError:
    nltk.download('brown')  # Download if not found

# UnigramTagger: learns POS tags from the Brown corpus, falls back to default_tagger if unknown
unigram_tagger = UnigramTagger(nltk.corpus.brown.tagged_sents(), backoff=default_tagger)

# Apply POS tagging to our tokens
pos_tags = unigram_tagger.tag(tokens)

print("Part-of-Speech Tags:")  # Display each word with its POS tag
print(pos_tags)
print()

# ------------------------------
# Step 4: Improved Named Entity Recognition (NER)
# ------------------------------
# Named Entity Recognition identifies "real-world" entities like people, places, and organizations
# Here we use a simple rule: group consecutive proper nouns to detect full names

named_entities = []  # List to store detected entities
current_entity = []  # Temporary list to build multi-word entities

for word, tag in pos_tags:
    # Tags 'NP', 'NNP', 'NNPS' usually indicate proper nouns
    if tag in ('NP', 'NNP', 'NNPS'):
        current_entity.append(word)  # Add word to current entity
    else:
        # If we reach a non-proper noun, save the current entity (if any)
        if current_entity:
            named_entities.append(" ".join(current_entity))  # Combine words into a full name
            current_entity = []  # Reset for next entity

# Add the last entity if text ends with a proper noun
if current_entity:
    named_entities.append(" ".join(current_entity))

print("Named Entities (Full Names):")  # Display the list of detected full names
print(named_entities)
