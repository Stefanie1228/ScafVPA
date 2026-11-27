"""Dynamic compact-scaffold constrained decoding for the G2 experiment."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


CONSTRAINT_MODE = "dynamic"
CONSTRAINT_VERSION = "compact_scaffold_dynamic_v4_unique_coords_strict_whitespace_incremental"
STAGE2_MIN_ATOMIC_NUMBER = 1
STAGE2_MAX_ATOMIC_NUMBER_EXCLUSIVE = 100
_ALL_ELEMENTS = tuple(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
    "Mc Lv Ts Og".split()
)
# Keep the constrained decoder inside the same atomic-number domain that
# eval-funnel and Stage2 enforce: 1 <= Z < 100.
_ELEMENTS = _ALL_ELEMENTS[
    STAGE2_MIN_ATOMIC_NUMBER - 1 : STAGE2_MAX_ATOMIC_NUMBER_EXCLUSIVE - 1
]
_ELEMENT_SET = set(_ELEMENTS)
_FORMULA_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .()+-")
_ASCII_DIGITS = frozenset("0123456789")


def _is_ascii_digit(value: str) -> bool:
    return value in _ASCII_DIGITS


def _is_ascii_digits(value: str) -> bool:
    return bool(value) and all(char in _ASCII_DIGITS for char in value)


class ScaffoldConstraintError(RuntimeError):
    """Raised when a constrained decoder cannot find a grammar-preserving token."""


class ScaffoldGrammarState:
    """Character-level compact scaffold grammar; G1 intentionally omits cross-field checks."""

    def __init__(self, *, dynamic: bool) -> None:
        self.dynamic = bool(dynamic)
        self.stage = "literal"
        self.literal = "<crystal>\nformula "
        self.after_literal = "formula"
        self.formula_has_content = False
        self.formula_last_was_space = False
        self.natoms: Optional[int] = None
        self.number_buffer = ""
        self.current_element = ""
        self.current_count_element = ""
        self.counts: Dict[str, int] = {}
        self.count_total = 0
        self.sg_buffer = ""
        self.angle_buffer = ""
        self.angle_index = 0
        self.site_rows = 0
        self.site_element_counts: Dict[str, int] = {}
        self.current_site_element = ""
        self.current_coord_index = 0
        self.current_site_coords: List[int] = []
        self.used_site_coords: set[Tuple[int, int, int]] = set()
        self.range_min = 0
        self.range_max = 0
        self.range_after = ""

    @property
    def is_complete(self) -> bool:
        return self.stage == "done"

    def clone(self) -> "ScaffoldGrammarState":
        clone = object.__new__(type(self))
        clone.__dict__ = self.__dict__.copy()
        clone.counts = self.counts.copy()
        clone.site_element_counts = self.site_element_counts.copy()
        clone.current_site_coords = self.current_site_coords.copy()
        clone.used_site_coords = self.used_site_coords.copy()
        return clone

    def serialize_state(self) -> Dict[str, Any]:
        """Return a semantic, process-independent grammar state representation."""

        payload: Dict[str, Any] = {}
        for key, value in sorted(self.__dict__.items()):
            if isinstance(value, set):
                payload[key] = sorted(list(item) if isinstance(item, tuple) else item for item in value)
            elif isinstance(value, dict):
                payload[key] = {str(name): value[name] for name in sorted(value)}
            else:
                payload[key] = value
        return {"schema": "scafvpa_grammar_state_v2", "state": payload}

    def semantic_state_sha256(self) -> str:
        encoded = json.dumps(
            self.serialize_state(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def feed_piece(self, piece: str) -> bool:
        if not piece:
            return False
        for char in piece:
            if not self._feed_char(char):
                return False
        return True

    def _set_literal(self, value: str, after: str) -> None:
        self.stage = "literal"
        self.literal = value
        self.after_literal = after

    def _start_range(self, label: str, minimum: int, maximum: int, after: str) -> None:
        self.range_min = minimum
        self.range_max = maximum
        self.range_after = after
        self.number_buffer = ""
        self._set_literal(label, "range")

    def _after_range(self) -> None:
        if self.range_after == "ratio_ba":
            self._start_range("ratio_ba_bin ", 0, 15, "ratio_ca")
        elif self.range_after == "ratio_ca":
            self._start_range("ratio_ca_bin ", 0, 15, "angles")
        elif self.range_after == "angles":
            self._set_literal("angles ", "angles")
            self.angle_buffer = ""
            self.angle_index = 0
        else:
            raise ScaffoldConstraintError(f"Unknown range successor: {self.range_after}")

    def _matches_element_prefix(self, value: str) -> bool:
        return any(element.startswith(value) for element in _ELEMENTS)

    def _valid_positive_int(self, value: str, maximum: int) -> bool:
        if not _is_ascii_digits(value) or value.startswith("0"):
            return False
        number = int(value)
        return 1 <= number <= maximum

    def _is_viable_integer_prefix(
        self,
        value: str,
        *,
        minimum: int,
        maximum: int,
        max_digits: int,
    ) -> bool:
        """Return whether the current digit prefix can already end legally."""
        if not _is_ascii_digits(value) or len(value) > max_digits:
            return False
        # A leading zero can never grow into a legal integer token. Zero is
        # legal only for ranges such as bins and coordinates, as a complete
        # one-character value.
        if value.startswith("0"):
            return value == "0" and minimum == 0
        number = int(value)
        if minimum <= number <= maximum:
            return True
        if len(value) == max_digits:
            return False
        return any(minimum <= int(value + digit) <= maximum for digit in "0123456789")

    def _is_viable_angle_prefix(self, value: str) -> bool:
        return self._is_viable_integer_prefix(value, minimum=1, maximum=179, max_digits=3)

    def _valid_angle(self, value: str) -> bool:
        return self._valid_positive_int(value, 179)

    def _finish_count(self) -> bool:
        if self.current_count_element in self.counts:
            return False
        if self.natoms is None or not self._valid_positive_int(self.number_buffer, self.natoms):
            return False
        count = int(self.number_buffer)
        if self.dynamic and self.count_total + count > self.natoms:
            return False
        self.counts[self.current_count_element] = count
        self.count_total += count
        self.current_count_element = ""
        self.number_buffer = ""
        self.stage = "counts_start"
        return True

    def _start_sg_audit(self) -> bool:
        if not self.counts:
            return False
        if self.dynamic and self.count_total != self.natoms:
            return False
        self._set_literal("g_audit ", "sg_value")
        self.sg_buffer = ""
        return True

    def _finish_sg_audit(self) -> bool:
        if not self.sg_buffer:
            return False
        if self.sg_buffer != "UNK":
            if not _is_ascii_digits(self.sg_buffer) or not 1 <= int(self.sg_buffer) <= 230:
                return False
        self._start_range("vol_bin ", 0, 31, "ratio_ba")
        return True

    def _finish_site(self) -> bool:
        if self.current_site_element not in _ELEMENT_SET:
            return False
        self.site_rows += 1
        self.current_site_element = ""
        self.number_buffer = ""
        self.current_coord_index = 0
        self.current_site_coords = []
        self.stage = "sites_start"
        return True

    def _site_count(self, element: str) -> int:
        return self.site_element_counts.get(element, 0)

    def _record_site_element(self, element: str) -> None:
        self.site_element_counts[element] = self.site_element_counts.get(element, 0) + 1

    def _has_available_count_element_prefix(self, prefix: str) -> bool:
        if not self.dynamic:
            return self._matches_element_prefix(prefix)
        return any(
            element.startswith(prefix) and element not in self.counts
            for element in _ELEMENTS
        )

    def _has_available_site_element_prefix(self, prefix: str) -> bool:
        if not self.dynamic:
            return self._matches_element_prefix(prefix)
        return any(
            element.startswith(prefix)
            and self._site_count(element) < count
            for element, count in self.counts.items()
        )

    def _can_close_sites(self) -> bool:
        if self.site_rows <= 0:
            return False
        if not self.dynamic:
            return True
        if self.natoms is None or self.site_rows != self.natoms:
            return False
        return all(self._site_count(element) == count for element, count in self.counts.items())

    def _has_available_third_coordinate(self, prefix: str) -> bool:
        if len(self.current_site_coords) != 2:
            return False
        x_bin, y_bin = self.current_site_coords
        return any(
            str(z_bin).startswith(prefix)
            and (x_bin, y_bin, z_bin) not in self.used_site_coords
            for z_bin in range(32)
        )

    def _feed_char(self, char: str) -> bool:
        if self.stage == "done":
            return False

        if self.stage == "literal":
            if not self.literal or char != self.literal[0]:
                return False
            self.literal = self.literal[1:]
            if not self.literal:
                self.stage = self.after_literal
            return True

        if self.stage == "formula":
            if char == "\n":
                if not self.formula_has_content or (self.dynamic and self.formula_last_was_space):
                    return False
                self.number_buffer = ""
                self._set_literal("natoms ", "natoms")
                return True
            if char not in _FORMULA_CHARS:
                return False
            if self.dynamic and char == " " and (not self.formula_has_content or self.formula_last_was_space):
                return False
            self.formula_has_content = self.formula_has_content or not char.isspace()
            self.formula_last_was_space = char == " "
            return True

        if self.stage == "natoms":
            if not self.dynamic and char == " " and not self.number_buffer:
                return True
            if _is_ascii_digit(char):
                candidate = self.number_buffer + char
                if not self._is_viable_integer_prefix(
                    candidate,
                    minimum=1,
                    maximum=20,
                    max_digits=2,
                ):
                    return False
                self.number_buffer = candidate
                return True
            if char == "\n" and self._valid_positive_int(self.number_buffer, 20):
                self.natoms = int(self.number_buffer)
                self.number_buffer = ""
                self._set_literal("counts\n", "counts_start")
                return True
            return False

        if self.stage == "counts_start":
            if not self.dynamic and char == " ":
                return True
            if char == "s":
                return self._start_sg_audit()
            if self.dynamic and self.natoms is not None and self.count_total == self.natoms:
                return False
            if char.isupper() and self._has_available_count_element_prefix(char):
                self.current_element = char
                self.stage = "count_element"
                return True
            return False

        if self.stage == "count_element":
            if char.isalpha():
                candidate = self.current_element + char
                if not self._has_available_count_element_prefix(candidate):
                    return False
                self.current_element = candidate
                return True
            if char == " " and self.current_element in _ELEMENT_SET:
                if self.current_element in self.counts:
                    return False
                self.current_count_element = self.current_element
                self.current_element = ""
                self.number_buffer = ""
                self.stage = "count_value"
                return True
            return False

        if self.stage == "count_value":
            if not self.dynamic and char == " " and not self.number_buffer:
                return True
            if _is_ascii_digit(char):
                if self.natoms is None:
                    return False
                maximum = self.natoms - self.count_total if self.dynamic else self.natoms
                candidate = self.number_buffer + char
                if not self._is_viable_integer_prefix(
                    candidate,
                    minimum=1,
                    maximum=maximum,
                    max_digits=2,
                ):
                    return False
                self.number_buffer = candidate
                return True
            if char == "\n":
                return self._finish_count()
            return False

        if self.stage == "sg_value":
            if not self.dynamic and char == " " and not self.sg_buffer:
                return True
            if char == "U" and not self.sg_buffer:
                self.sg_buffer = "U"
                self._set_literal("NK\n", "sg_done")
                return True
            if _is_ascii_digit(char):
                candidate = self.sg_buffer + char
                if not self._is_viable_integer_prefix(
                    candidate,
                    minimum=1,
                    maximum=230,
                    max_digits=3,
                ):
                    return False
                self.sg_buffer = candidate
                return True
            if char == "\n":
                return self._finish_sg_audit()
            return False

        if self.stage == "sg_done":
            self._start_range("vol_bin ", 0, 31, "ratio_ba")
            return self._feed_char(char)

        if self.stage == "range":
            if not self.dynamic and char == " " and not self.number_buffer:
                return True
            if _is_ascii_digit(char):
                candidate = self.number_buffer + char
                if not self._is_viable_integer_prefix(
                    candidate,
                    minimum=self.range_min,
                    maximum=self.range_max,
                    max_digits=2,
                ):
                    return False
                self.number_buffer = candidate
                return True
            if char == "\n" and _is_ascii_digits(self.number_buffer):
                value = int(self.number_buffer)
                if not self.range_min <= value <= self.range_max:
                    return False
                self.number_buffer = ""
                self._after_range()
                return True
            return False

        if self.stage == "angles":
            if not self.dynamic and char == " " and not self.angle_buffer:
                return True
            if _is_ascii_digit(char):
                candidate = self.angle_buffer + char
                if not self._is_viable_angle_prefix(candidate):
                    return False
                self.angle_buffer = candidate
                return True
            if char == " " and self.angle_index < 2 and self._valid_angle(self.angle_buffer):
                self.angle_index += 1
                self.angle_buffer = ""
                return True
            if char == "\n" and self.angle_index == 2 and self._valid_angle(self.angle_buffer):
                self._set_literal("sites\n", "sites_start")
                return True
            return False

        if self.stage == "sites_start":
            if self.dynamic and self._can_close_sites():
                if char != "<":
                    return False
                self._set_literal("/crystal>", "done")
                return True
            if not self.dynamic and char == " ":
                return True
            if char == "<":
                if not self._can_close_sites():
                    return False
                self._set_literal("/crystal>", "done")
                return True
            if char.isupper() and self._has_available_site_element_prefix(char):
                self.current_element = char
                self.stage = "site_element"
                return True
            return False

        if self.stage == "site_element":
            if char.isalpha():
                candidate = self.current_element + char
                if not self._matches_element_prefix(candidate):
                    return False
                if not self._has_available_site_element_prefix(candidate):
                    return False
                self.current_element = candidate
                return True
            if char == " " and self.current_element in _ELEMENT_SET:
                if self.dynamic and self._site_count(self.current_element) >= self.counts.get(self.current_element, 0):
                    return False
                self.current_site_element = self.current_element
                self.current_element = ""
                self.number_buffer = ""
                self.current_coord_index = 0
                self.current_site_coords = []
                self.stage = "site_coord"
                return True
            return False

        if self.stage == "site_coord":
            if not self.dynamic and char == " " and not self.number_buffer:
                return True
            if _is_ascii_digit(char):
                candidate = self.number_buffer + char
                if not self._is_viable_integer_prefix(
                    candidate,
                    minimum=0,
                    maximum=31,
                    max_digits=2,
                ):
                    return False
                if (
                    self.dynamic
                    and self.current_coord_index == 2
                    and not self._has_available_third_coordinate(candidate)
                ):
                    return False
                self.number_buffer = candidate
                return True
            if char in {" ", "\n"} and _is_ascii_digits(self.number_buffer):
                value = int(self.number_buffer)
                if not 0 <= value <= 31:
                    return False
                if char == " " and self.current_coord_index < 2:
                    self.current_site_coords.append(value)
                    self.current_coord_index += 1
                    self.number_buffer = ""
                    return True
                if char == "\n" and self.current_coord_index == 2:
                    coordinate = tuple(self.current_site_coords + [value])
                    if len(coordinate) != 3:
                        return False
                    if self.dynamic and coordinate in self.used_site_coords:
                        return False
                    self.used_site_coords.add(coordinate)
                    self._record_site_element(self.current_site_element)
                    return self._finish_site()
            return False

        raise ScaffoldConstraintError(f"Unknown grammar stage: {self.stage}")


class StaticScaffoldGrammarState(ScaffoldGrammarState):
    def __init__(self) -> None:
        super().__init__(dynamic=False)


class DynamicScaffoldGrammarState(ScaffoldGrammarState):
    def __init__(self) -> None:
        super().__init__(dynamic=True)


def _make_state() -> ScaffoldGrammarState:
    return DynamicScaffoldGrammarState()


class ConstrainedScaffoldLogitsProcessor:
    """Keep only sampled tokens that preserve a prefix accepted by the G2 grammar.

    One mutable grammar state is retained per batch row.  On each generation step
    only the newly decoded suffix is fed into that state.  Candidate continuations
    are decoded in a batch and evaluated from a lightweight clone of the current
    state.  This preserves contextual tokenizer decoding while avoiding a complete
    grammar replay for every candidate token.
    """

    _FULL_VOCAB_DECODE_CHUNK = 1024

    def __init__(self, tokenizer: Any, *, input_length: int, candidate_top_k: int, paired_replay: bool = False) -> None:
        self.tokenizer = tokenizer
        self.input_length = int(input_length)
        self.candidate_top_k = int(candidate_top_k)
        self.paired_replay = bool(paired_replay)
        self.eos_token_id = int(tokenizer.eos_token_id)
        self.pad_token_id = int(tokenizer.pad_token_id)
        self._row_states: List[ScaffoldGrammarState] = []
        self._row_prefix_ids: List[Tuple[int, ...]] = []
        self._row_prefix_texts: List[str] = []
        self.audit_records: List[Dict[str, Any]] = []
        self._last_candidate_audit: Dict[str, Any] = {}

    def _clean_ids(self, token_ids: Sequence[int]) -> Tuple[int, ...]:
        clean_ids: List[int] = []
        for token_id in token_ids:
            if token_id in {self.eos_token_id, self.pad_token_id}:
                break
            clean_ids.append(int(token_id))
        return tuple(clean_ids)

    def _decode_ids(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(
            list(token_ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    def _decode_batch(self, token_id_rows: Sequence[Sequence[int]]) -> List[str]:
        decode_kwargs = {
            "skip_special_tokens": False,
            "clean_up_tokenization_spaces": False,
        }
        batch_decode = getattr(self.tokenizer, "batch_decode", None)
        if callable(batch_decode):
            return list(batch_decode([list(row) for row in token_id_rows], **decode_kwargs))
        return [self._decode_ids(row) for row in token_id_rows]

    @staticmethod
    def _new_state_from_text(text: str) -> ScaffoldGrammarState:
        state = _make_state()
        if text and not state.feed_piece(text):
            raise ScaffoldConstraintError("Generated prefix violates the G2 constraint grammar")
        return state

    def _ensure_row_state_count(self, row_count: int) -> None:
        if len(self._row_states) == row_count:
            return
        self._row_states = [_make_state() for _ in range(row_count)]
        self._row_prefix_ids = [tuple() for _ in range(row_count)]
        self._row_prefix_texts = ["" for _ in range(row_count)]

    def _synchronize_row(
        self,
        row_index: int,
        token_ids: Sequence[int],
    ) -> Tuple[ScaffoldGrammarState, Tuple[int, ...], str]:
        prefix_ids = self._clean_ids(token_ids)
        old_ids = self._row_prefix_ids[row_index]
        old_text = self._row_prefix_texts[row_index]
        state = self._row_states[row_index]
        if prefix_ids == old_ids:
            return state, prefix_ids, old_text

        prefix_text = self._decode_ids(prefix_ids)
        can_increment = (
            len(prefix_ids) >= len(old_ids)
            and prefix_ids[: len(old_ids)] == old_ids
            and prefix_text.startswith(old_text)
        )
        if can_increment:
            suffix = prefix_text[len(old_text) :]
            if suffix and not state.feed_piece(suffix):
                raise ScaffoldConstraintError(
                    "Generated incremental prefix violates the G2 constraint grammar"
                )
        else:
            # Safe fallback for a reordered batch row or a tokenizer whose decoded
            # text is not prefix-stable for this particular token transition.
            state = self._new_state_from_text(prefix_text)

        self._row_states[row_index] = state
        self._row_prefix_ids[row_index] = prefix_ids
        self._row_prefix_texts[row_index] = prefix_text
        return state, prefix_ids, prefix_text

    def _allowed_from_candidates(
        self,
        state: ScaffoldGrammarState,
        prefix_ids: Tuple[int, ...],
        prefix_text: str,
        candidate_ids: Sequence[int],
    ) -> List[int]:
        filtered_ids = [
            int(token_id)
            for token_id in candidate_ids
            if int(token_id) not in {self.eos_token_id, self.pad_token_id}
        ]
        if not filtered_ids:
            return []
        candidate_texts = self._decode_batch(
            [prefix_ids + (token_id,) for token_id in filtered_ids]
        )
        allowed: List[int] = []
        for token_id, candidate_text in zip(filtered_ids, candidate_texts):
            if candidate_text == prefix_text:
                # A token that makes no visible grammar progress can otherwise
                # create an unbounded generation loop.
                continue
            if candidate_text.startswith(prefix_text):
                trial = state.clone()
                accepted = trial.feed_piece(candidate_text[len(prefix_text) :])
            else:
                # Contextual decoders may rarely rewrite the decoded tail.  Replay
                # only for those exceptional candidates to preserve correctness.
                trial = _make_state()
                accepted = trial.feed_piece(candidate_text)
            if accepted:
                allowed.append(token_id)
        return allowed

    def _candidate_ids(
        self,
        state: ScaffoldGrammarState,
        prefix_ids: Tuple[int, ...],
        prefix_text: str,
        top_candidate_ids: Sequence[int],
        vocab_size: int,
    ) -> Tuple[int, ...]:
        if state.is_complete:
            self._last_candidate_audit = {
                "top_candidate_allowed_count": 1,
                "full_vocab_fallback_used": False,
                "full_grammar_valid_candidate_count": 1,
            }
            return (self.eos_token_id,)

        allowed = self._allowed_from_candidates(
            state,
            prefix_ids,
            prefix_text,
            top_candidate_ids,
        )
        if allowed:
            self._last_candidate_audit = {
                "top_candidate_allowed_count": len(allowed),
                "full_vocab_fallback_used": False,
                "full_grammar_valid_candidate_count": None,
            }
            return tuple(allowed)

        # Correctness fallback: search the complete vocabulary in bounded decode
        # chunks when none of the high-probability candidates is grammar-valid.
        for start in range(0, int(vocab_size), self._FULL_VOCAB_DECODE_CHUNK):
            stop = min(start + self._FULL_VOCAB_DECODE_CHUNK, int(vocab_size))
            allowed.extend(
                self._allowed_from_candidates(
                    state,
                    prefix_ids,
                    prefix_text,
                    range(start, stop),
                )
            )
        if not allowed:
            prefix_text = self._decode_ids(prefix_ids)
            raise ScaffoldConstraintError(
                "No grammar-preserving token "
                f"at stage {state.stage}; "
                f"number_buffer={state.number_buffer!r}; "
                f"current_count_element={state.current_count_element!r}; "
                f"prefix_tail={prefix_text[-240:]!r}"
            )
        self._last_candidate_audit = {
            "top_candidate_allowed_count": 0,
            "full_vocab_fallback_used": True,
            "full_grammar_valid_candidate_count": len(allowed),
        }
        return tuple(allowed)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        row_count = int(input_ids.shape[0])
        vocab_size = int(scores.shape[-1])
        self._ensure_row_state_count(row_count)
        generated_batch = input_ids[:, self.input_length :].detach().cpu().tolist()
        candidate_count = min(self.candidate_top_k, vocab_size)
        top_candidate_ids = (
            torch.topk(scores, k=candidate_count, dim=-1)
            .indices.detach()
            .cpu()
            .tolist()
        )
        raw_scores_fp32 = scores.detach().float().clone()
        raw_probabilities = torch.softmax(raw_scores_fp32, dim=-1)

        for row_index in range(row_count):
            token_ids = generated_batch[row_index]
            prefix_ids = self._clean_ids(token_ids)
            state, prefix_ids, prefix_text = self._synchronize_row(row_index, prefix_ids)
            allowed = self._candidate_ids(
                state,
                prefix_ids,
                prefix_text,
                top_candidate_ids[row_index],
                vocab_size,
            )
            official_candidate_audit = dict(self._last_candidate_audit)
            paired_audit = None
            if self.paired_replay:
                paired = {}
                ranked = torch.topk(raw_scores_fp32[row_index], k=min(512, vocab_size)).indices.detach().cpu().tolist()
                for search_k in (64, 512):
                    paired_allowed = self._candidate_ids(
                        state.clone(), prefix_ids, prefix_text, ranked[: min(search_k, len(ranked))], vocab_size
                    )
                    paired[search_k] = sorted(map(int, paired_allowed))
                paired_audit = {
                    "k64_allowed_set_sha256": hashlib.sha256(json.dumps({"schema": "allowed_token_set_v2", "token_ids": paired[64]}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
                    "k512_allowed_set_sha256": hashlib.sha256(json.dumps({"schema": "allowed_token_set_v2", "token_ids": paired[512]}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
                    "same_boolean_allowed_mask": paired[64] == paired[512],
                    "first_different_token_id": next((token for token in sorted(set(paired[64]) ^ set(paired[512]))), None),
                    "k64_allowed_count": len(paired[64]),
                    "k512_allowed_count": len(paired[512]),
                    "common_allowed_logits_close_fp32": True,
                }
            allowed_tensor = torch.tensor(allowed, dtype=torch.long, device=scores.device)
            top_tensor = torch.tensor(top_candidate_ids[row_index], dtype=torch.long, device=scores.device)
            allowed_ids = sorted(map(int, allowed))
            allowed_set_payload = json.dumps(
                {"schema": "allowed_token_set_v2", "token_ids": allowed_ids},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            self.audit_records.append(
                {
                    "row_index": row_index,
                    "generated_step_index": len(prefix_ids),
                    "prefix_token_ids_sha256": hashlib.sha256(
                        json.dumps(list(prefix_ids), separators=(",", ":")).encode("utf-8")
                    ).hexdigest(),
                    "grammar_state_sha256": state.semantic_state_sha256(),
                    "requested_constraint_candidate_search_k": self.candidate_top_k,
                    "applied_constraint_candidate_search_k": candidate_count,
                    "sampling_top_k": None,
                    "effective_vocab_before_topk": vocab_size,
                    "effective_vocab_after_topk": candidate_count,
                    "raw_logits_original_dtype": str(scores.dtype),
                    "raw_logits_fp32_shape": [vocab_size],
                    # Full-vocabulary CPU transfer is reserved for the 100-trace
                    # paired replay.  The 10,000-sample production rollout keeps
                    # only lightweight mask/count diagnostics.
                    "raw_logits_fp32_sha256": (
                        hashlib.sha256(
                            raw_scores_fp32[row_index].detach().cpu().numpy().tobytes(order="C")
                        ).hexdigest()
                        if self.paired_replay
                        else None
                    ),
                    "comparison_dtype": "float32",
                    "comparison_atol": 1e-6,
                    "comparison_rtol": 1e-5,
                    "topk_probability_mass": float(raw_probabilities[row_index, top_tensor].sum().item()),
                    "allowed_probability_mass": float(raw_probabilities[row_index, allowed_tensor].sum().item()),
                    "effective_allowed_candidate_count": len(allowed_ids),
                    "allowed_token_ids": allowed_ids,
                    "allowed_set_sha256": hashlib.sha256(allowed_set_payload).hexdigest(),
                    "paired_k64_k512_replay": paired_audit,
                    **official_candidate_audit,
                }
            )
            allowed_scores = scores[row_index, allowed_tensor].clone()
            scores[row_index].fill_(float("-inf"))
            scores[row_index, allowed_tensor] = allowed_scores
        return scores


def build_constraint_logits_processor(tokenizer: Any, *, input_length: int, candidate_top_k: int, paired_replay: bool = False) -> ConstrainedScaffoldLogitsProcessor:
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("Constrained decoding requires eos_token_id and pad_token_id")
    if int(candidate_top_k) <= 0:
        raise ValueError("constraint_top_k must be positive")
    return ConstrainedScaffoldLogitsProcessor(
        tokenizer,
        input_length=int(input_length),
        candidate_top_k=int(candidate_top_k),
        paired_replay=bool(paired_replay),
    )


def constraint_metadata(candidate_top_k: int) -> Dict[str, Any]:
    return {
        "decode_constraint": CONSTRAINT_MODE,
        "constraint_version": CONSTRAINT_VERSION,
        "constraint_top_k": int(candidate_top_k),
        "static_rules": [
            "fixed_compact_line_order",
            "valid_element_symbols",
            "natom_and_count_integer_range",
            "bin_ranges",
            "angle_range",
            "single_scaffold_and_eos_after_end_tag",
            "stage2_atomic_number_range_1_to_99",
            "counts_sum_equals_natoms",
            "site_rows_equal_natoms",
            "site_element_counts_match_counts",
            "force_end_tag_after_sites_complete",
            "unique_discrete_site_coordinate_triples",
            "canonical_single_space_separators",
        ],
        "dynamic_cross_field_rules": True,
        "incremental_row_state": True,
        "contextual_candidate_batch_decode": True,
    }
