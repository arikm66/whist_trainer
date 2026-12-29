# Frisch (Shuffle) 3-Card Selection Rules

**Version:** `1.0`  
**Config File:** `config/frisch_rules.json`

This document defines the deterministic, rule-based heuristic for selecting **3 cards to pass** during a Frisch round in Contract Whist (when all 4 players pass in the trump auction). Both the Python trainer (`whist_trainer`) and the Node.js/React game (`Cards4Therapy`) share the same `config/frisch_rules.json` so AI behavior stays identical across evaluation and production.

---

## 1. Objective

Select the **3 lowest-scoring cards** from a player's 13-card hand to pass to the next player.  
* **Lower score** = pass first (junk, isolated low cards, short-suit shedding).  
* **Higher score** = keep (high honors, long suits, connected honors).

---

## 2. Scoring Formula

For each card `c` in the 13-card hand, compute:

```text
score(c) = rank_penalty[c.rank]
         + suit_length_bonus[suit_length(c.suit)]
         + honor_sequence_bonus(c)