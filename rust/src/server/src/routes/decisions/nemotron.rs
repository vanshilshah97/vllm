// SPDX-License-Identifier: Apache-2.0
//! NemotronForDecision reads: Python's `NemotronDecisionStrategy` and
//! `NemotronDecisionPrompt` (vllm/entrypoints/openai/decisions/strategies.py).
//!
//! One prompt per question: the checkpoint's `decision_template.jinja` around a
//! JSON object with the state, the question and its coded options, ending in
//! the mask token that is read. With `state_end_token_id` the prompt writes that
//! token right after the state value; a packed read
//! (`read_kwargs.decision_attention_layout = state_sees_no_questions`) shares
//! the tokens through it and reads every question in one forward.
//!
//! Every step below mirrors the Python code, so prompts, token ids, engine
//! requests and answers are the same.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::PathBuf;

use futures::future;
use regex::Regex;
use serde_json::{Map, Value, json};
use vllm_chat::ChatLlm;
use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_text::backend::hf::HfOverrides;
use vllm_text::{FinishReason, Prompt, TextDecodeOptions, TextOutputStreamExt as _, TextRequest};

use super::next_token::QuestionRead;
use super::structured::QuestionSpec;
use crate::error::{
    ApiError, bail_invalid_request, engine_error, invalid_request, server_error, text_request_error,
};
use crate::routes::generative_scoring::label_logprobs;

const ATTENTION_LAYOUT: &str = "decision_attention_layout";
const OWN_QUESTION: &str = "state_sees_own_question";
const PAIRED_QUESTION: &str = "state_sees_paired_question"; // alias of OWN_QUESTION
const NO_QUESTIONS: &str = "state_sees_no_questions";
const SEGMENT_LENGTHS: &str = "segment_lengths";
const MAX_KEY_ROWS: usize = 1 << 20;
const MAX_LOGPROB_TOKEN_IDS: usize = 256;
const NOUL_OPTIONS: [&str; 2] = ["false", "true"];
const NOUL_MEANINGS: [&str; 2] = [
    "No, the condition does not hold.",
    "Yes, the condition holds.",
];
/// Replaces `decision_content` when the template is split once at startup.
const CONTENT_MARK: &str = "\u{10fffd}NEMOTRON-DECISION-CONTENT\u{10fffd}";

/// Python's `json.dumps(value, ensure_ascii=False)`.
fn dumps(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Number(number) if number.is_f64() => {
            out.push_str(&python_float(number.as_f64().expect("an f64 number")));
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::from(key.as_str()).to_string());
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
        // null, booleans, integers and strings: as serde_json writes them.
        other => out.push_str(&other.to_string()),
    }
}

/// Python's `repr` of a finite float: the shortest digits that round-trip,
/// positional for a decimal exponent from -4 to 15, else `d.ddde-05`.
fn python_float(x: f64) -> String {
    let shortest = format!("{x:e}");
    let (mantissa, exponent) = shortest.split_once('e').expect("an exponent");
    let exponent: i32 = exponent.parse().expect("a decimal exponent");
    if !(-4..16).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{:02}", exponent.abs());
    }
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if exponent < 0 {
        let zeros = "0".repeat((-exponent - 1) as usize);
        return format!("{sign}0.{zeros}{digits}");
    }
    let whole = exponent as usize + 1;
    if digits.len() <= whole {
        let zeros = "0".repeat(whole - digits.len());
        format!("{sign}{digits}{zeros}.0")
    } else {
        format!("{sign}{}.{}", &digits[..whole], &digits[whole..])
    }
}

/// CPython's float `sum` (compensated, 3.12+).
fn py_sum(values: &[f64]) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for &x in values {
        let t = s + x;
        if s.abs() >= x.abs() {
            c += (s - t) + x;
        } else {
            c += (x - t) + s;
        }
        s = t;
    }
    s + c
}

/// Python's `label_softmax` with CPython's `sum`.
fn softmax(logprobs: &[f64]) -> Vec<f64> {
    let top = logprobs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logprobs.iter().map(|lp| (lp - top).exp()).collect();
    let total = py_sum(&weights);
    weights.iter().map(|w| w / total).collect()
}

fn key_rows(lengths: &[usize]) -> usize {
    lengths[0] * lengths.len() + lengths[1..].iter().sum::<usize>()
}

/// One question as the checkpoint reads it (`transformers.decision.Question`).
struct AskedQuestion {
    kind: &'static str,
    instructions: Value,
    options: Vec<String>,
    labels: Vec<String>,
    meanings: Vec<Value>,
}

pub(crate) struct NemotronReads {
    prefix: String,
    suffix: String,
    mask_token_id: u32,
    state_end: (String, u32),
    split_state: bool,
    labels: HashMap<&'static str, Vec<String>>,
    codes: HashMap<&'static str, Vec<u32>>,
    temperature: HashMap<&'static str, f64>,
    max_questions: usize,
    max_input_tokens: usize,
    packed_default: bool,
    controls: Option<Regex>,
    max_pack_tokens: usize,
    max_row_codes: usize,
}

fn kind_name(kind: &str) -> Option<&'static str> {
    match kind {
        "noul" => Some("noul"),
        "choice" => Some("choice"),
        "score" => Some("score"),
        _ => None,
    }
}

impl NemotronReads {
    /// The checkpoint files `load` reads, in the order it takes their paths.
    pub(crate) const FILES: [&str; 4] = [
        "decision.json",
        "config.json",
        "decision_template.jinja",
        "tokenizer.json",
    ];

    /// Read the checkpoint's decision files, like `NemotronDecisionPrompt.__init__`.
    pub(crate) fn load(
        chat: &ChatLlm,
        files: &[Option<PathBuf>; 4],
        hf_overrides: &HfOverrides,
        max_logprobs: Option<i32>,
        max_model_len: Option<usize>,
    ) -> Result<Self, String> {
        let read = |name: &str| {
            let path =
                Self::FILES.iter().position(|f| *f == name).and_then(|i| files[i].as_deref());
            let path = path.ok_or_else(|| format!("the model has no {name}"))?;
            std::fs::read_to_string(path).map_err(|e| format!("{name}: {e}"))
        };
        let config: Value =
            serde_json::from_str(&read("decision.json")?).map_err(|e| e.to_string())?;
        let mut hf: Value =
            serde_json::from_str(&read("config.json")?).map_err(|e| e.to_string())?;
        // Python reads these keys from the config `--hf-overrides` has patched.
        hf_overrides.apply(&mut hf);
        if config["noul_options"] != json!(NOUL_OPTIONS) {
            return Err("NemotronForDecision codes false before true".into());
        }
        let template = read("decision_template.jinja")?;
        let tokenizer = chat.text().tokenizer();

        // The template around a placeholder content, rendered once.
        let mut env = minijinja::Environment::new();
        env.add_template("decision", &template).map_err(|e| e.to_string())?;
        let rendered = (env.get_template("decision").unwrap())
            .render(minijinja::context! {
                messages => vec![minijinja::context! { role => "user", content => "" }],
                decision_content => CONTENT_MARK,
                add_generation_prompt => false,
            })
            .map_err(|e| e.to_string())?;
        let (prefix, suffix) = rendered
            .split_once(CONTENT_MARK)
            .ok_or("decision_template.jinja does not write decision_content")?;
        if suffix.contains(CONTENT_MARK) {
            return Err("decision_template.jinja writes decision_content twice".into());
        }

        let mask_token_id =
            hf["mask_token_id"].as_u64().ok_or("config.json: no mask_token_id")? as u32;
        let state_end_id = hf["state_end_token_id"]
            .as_u64()
            .ok_or("this port serves checkpoints with state_end_token_id only")?
            as u32;
        let added = tokenizer.added_vocab();
        let state_end_token = (added.iter())
            .find(|(_, id)| *id == state_end_id)
            .map(|(t, _)| t.clone())
            .ok_or("state_end_token_id is not an added token")?;
        if state_end_id == mask_token_id {
            return Err("state_end_token_id is the mask token".into());
        }
        let layout = hf[ATTENTION_LAYOUT].as_str().unwrap_or(OWN_QUESTION);
        let packed_default = match layout {
            OWN_QUESTION | PAIRED_QUESTION => false,
            NO_QUESTIONS => true,
            other => return Err(format!("{ATTENTION_LAYOUT} {other:?} is not served")),
        };

        // Added tokens, longest first (Python's `controls`).
        let mut added_texts: Vec<&str> = added.iter().map(|(t, _)| t.as_str()).collect();
        added_texts.sort_by_key(|text| std::cmp::Reverse(text.chars().count()));
        let controls = if added_texts.is_empty() {
            None
        } else {
            let pattern =
                added_texts.iter().map(|t| regex::escape(t)).collect::<Vec<_>>().join("|");
            Some(Regex::new(&pattern).map_err(|e| e.to_string())?)
        };
        // split_state: the separator matches only as itself (tokenizer.json flags),
        // and no other added token contains it.
        let tok_json: Value =
            serde_json::from_str(&read("tokenizer.json")?).map_err(|e| e.to_string())?;
        let flags_ok = (tok_json["added_tokens"].as_array().into_iter().flatten())
            .find(|t| t["id"].as_u64() == Some(state_end_id as u64))
            .is_some_and(|t| {
                ["normalized", "single_word", "lstrip", "rstrip"]
                    .iter()
                    .all(|k| !t[*k].as_bool().unwrap_or(false))
            });
        let contained = added_texts
            .iter()
            .any(|t| *t != state_end_token && t.contains(state_end_token.as_str()));
        let split_state = flags_ok && !contained;

        let mut labels = HashMap::new();
        let mut codes = HashMap::new();
        let mut temperature = HashMap::new();
        for kind in ["noul", "choice", "score"] {
            let list: Vec<String> =
                (config["labels"][kind].as_array().ok_or("decision.json: labels")?)
                    .iter()
                    .take(MAX_LOGPROB_TOKEN_IDS)
                    .map(|v| v.as_str().unwrap_or_default().to_owned())
                    .collect();
            let mut ids = Vec::with_capacity(list.len());
            for label in &list {
                let enc = tokenizer.encode(label, false).map_err(|e| e.to_string())?;
                if enc.len() != 1 || ids.contains(&enc[0]) {
                    return Err(format!("label {label:?} is not a distinct single token"));
                }
                ids.push(enc[0]);
            }
            temperature.insert(kind, config["temperature"][kind].as_f64().unwrap_or(1.0));
            labels.insert(kind, list);
            codes.insert(kind, ids);
        }
        let max_input_tokens = config["max_input_tokens"].as_u64().unwrap_or(131072) as usize;
        let max_prompt = max_input_tokens;
        let max_pack_tokens =
            max_model_len.map_or(max_prompt, |n| max_prompt.min(n.saturating_sub(1)));
        let max_row_codes = match max_logprobs {
            Some(-1) | None => usize::MAX,
            Some(n) => n.max(0) as usize,
        };
        let reads = Self {
            prefix: prefix.to_owned(),
            suffix: suffix.to_owned(),
            mask_token_id,
            state_end: (state_end_token, state_end_id),
            split_state,
            labels,
            codes,
            temperature,
            max_questions: config["max_questions"].as_u64().unwrap_or(64) as usize,
            max_input_tokens,
            packed_default,
            controls,
            max_pack_tokens,
            max_row_codes,
        };
        // Refuse a template that writes the state-end token itself.
        let probe = reads.ask_noul(Value::String(String::new()), &Value::Null);
        reads.closed_state_token_ids(chat, "null", &[probe])?;
        Ok(reads)
    }

    pub(crate) fn max_questions(&self) -> usize {
        self.max_questions
    }

    pub(crate) fn max_options(&self) -> usize {
        self.labels.values().map(Vec::len).max().unwrap_or(0)
    }

    fn ask_noul(&self, instructions: Value, criteria: &Value) -> AskedQuestion {
        let meanings = (0..2)
            .map(
                |i| match criteria.as_object().and_then(|m| m.get(NOUL_OPTIONS[i])) {
                    Some(v) => v.clone(),
                    None => Value::String(NOUL_MEANINGS[i].to_owned()),
                },
            )
            .collect();
        AskedQuestion {
            kind: "noul",
            instructions,
            options: NOUL_OPTIONS.iter().map(|s| (*s).to_owned()).collect(),
            labels: self.labels["noul"][..2].to_vec(),
            meanings,
        }
    }

    /// `checkpoint_question` for a /v1/systemone question.
    fn ask(&self, id: &str, spec: &QuestionSpec) -> Result<AskedQuestion, ApiError> {
        let kind = kind_name(&spec.question_type).expect("parse_questions checked the type");
        if kind == "noul" {
            return Ok(self.ask_noul(spec.instructions.clone(), &spec.criteria));
        }
        let (options, meanings): (Vec<String>, Vec<Value>) = if kind == "choice" {
            let map = spec.criteria.as_object().expect("parse_questions checked the criteria");
            map.iter().map(|(k, v)| (k.clone(), v.clone())).unzip()
        } else {
            let list = spec.criteria.as_array().expect("parse_questions checked the criteria");
            list.iter().enumerate().map(|(i, v)| (i.to_string(), v.clone())).unzip()
        };
        let labels = &self.labels[kind];
        if options.len() > labels.len() {
            bail_invalid_request!(
                "question '{id}': at most {} options for this model",
                labels.len()
            );
        }
        Ok(AskedQuestion {
            kind,
            instructions: spec.instructions.clone(),
            labels: labels[..options.len()].to_vec(),
            options,
            meanings,
        })
    }

    fn contents(state: &str, asked: &[AskedQuestion]) -> (String, Vec<String>) {
        let rests = (asked.iter())
            .map(|q| {
                let options: Vec<Value> = (q.labels.iter())
                    .zip(&q.options)
                    .zip(&q.meanings)
                    .map(|((code, option), meaning)| {
                        let mut m = Map::new();
                        m.insert("code".into(), Value::String(code.clone()));
                        m.insert("label".into(), Value::String(option.clone()));
                        m.insert("meaning".into(), meaning.clone());
                        Value::Object(m)
                    })
                    .collect();
                format!(
                    ", \"question\": {}, \"options\": {}}}",
                    dumps(&q.instructions),
                    dumps(&Value::Array(options))
                )
            })
            .collect();
        (format!("{{\"state\": {state}"), rests)
    }

    /// Python's `_plain`: in JSON text, write the first character of every
    /// added token inside a string as a \uXXXX escape.
    fn plain(&self, text: &str) -> String {
        let Some(controls) = &self.controls else {
            return text.to_owned();
        };
        if !controls.is_match(text) {
            return text.to_owned();
        }
        let string = Regex::new(r#"(?s)"([^"\\]*(?:\\.[^"\\]*)*)""#).unwrap();
        string
            .replace_all(text, |caps: &regex::Captures| {
                format!("\"{}\"", self.plain_string(&caps[1]))
            })
            .into_owned()
    }

    fn plain_string(&self, text: &str) -> String {
        let controls = self.controls.as_ref().unwrap();
        let escape_re = Regex::new(r"(?s)\\(?:u[0-9a-fA-F]{4}|.)").unwrap();
        let mut text = text.to_owned();
        loop {
            let escapes: Vec<(usize, usize)> =
                escape_re.find_iter(&text).map(|m| (m.start(), m.end())).collect();
            let mut ei = 0;
            let mut out = String::new();
            let mut changed = false;
            let (mut last, mut pos) = (0usize, 0usize);
            while let Some(m) = controls.find_at(&text, pos) {
                let start = m.start();
                while ei < escapes.len() && escapes[ei].1 <= start {
                    ei += 1;
                }
                if ei < escapes.len() && escapes[ei].0 <= start {
                    pos = start + text[start..].chars().next().unwrap().len_utf8();
                    continue;
                }
                let first = text[start..].chars().next().unwrap();
                out.push_str(&text[last..start]);
                // Python writes one \uXXXX of the code point (4+ hex digits).
                out.push_str(&format!("\\u{:04x}", first as u32));
                out.push_str(&text[start + first.len_utf8()..m.end()]);
                last = m.end();
                pos = m.end();
                changed = true;
            }
            if !changed {
                return text;
            }
            out.push_str(&text[last..]);
            text = out;
        }
    }

    fn render(&self, content: &str) -> String {
        format!("{}{}{}", self.prefix, content, self.suffix)
    }

    fn checked(&self, ids: Vec<u32>) -> Result<Vec<u32>, String> {
        if ids.last() != Some(&self.mask_token_id)
            || ids.iter().filter(|&&id| id == self.mask_token_id).count() != 1
        {
            return Err("decision_template.jinja must end in its only mask token".into());
        }
        Ok(ids)
    }

    /// Python's `_closed_state_token_ids` + `_remaining_prompt_ids`.
    fn closed_state_token_ids(
        &self,
        chat: &ChatLlm,
        state: &str,
        asked: &[AskedQuestion],
    ) -> Result<(Vec<Vec<u32>>, usize), String> {
        const ERR: &str = "The state-end token has to close the state once in every prompt, \
                           so decision_template.jinja must not write it";
        let tokenizer = chat.text().tokenizer();
        let encode = |t: &str| tokenizer.encode(t, false).map_err(|e| e.to_string());
        let (token, token_id) = (&self.state_end.0, self.state_end.1);
        let (shared, rests) = Self::contents(state, asked);
        let shared = self.plain(&shared) + token.as_str();
        let rendered: Vec<String> = rests
            .iter()
            .map(|rest| self.render(&(shared.clone() + self.plain(rest).as_str())))
            .collect();
        let first_text = &rendered[0];
        let first = self.checked(encode(first_text)?)?;
        if first.iter().filter(|&&id| id == token_id).count() != 1 {
            return Err(ERR.into());
        }
        let cut = first.iter().position(|&id| id == token_id).unwrap() + 1;
        let mut prompts = vec![first.clone()];
        if rendered.len() > 1 {
            let start = first_text.find(token.as_str());
            let can_reuse = self.split_state
                && start.is_some_and(|s| !first_text[s + token.len()..].contains(token.as_str()));
            let state_ids = &first[..cut];
            for text in &rendered[1..] {
                let (reuse, piece) = match start {
                    Some(s) if can_reuse && text.starts_with(&first_text[..s + token.len()]) => {
                        (true, &text[s..])
                    }
                    _ => (false, text.as_str()),
                };
                let ids = self.checked(encode(piece)?)?;
                if reuse && ids.first() != Some(&token_id) {
                    return Err(
                        "The tokenizer did not encode the state-end separator as the \
                                first token of the question suffix"
                            .into(),
                    );
                }
                if ids.iter().filter(|&&id| id == token_id).count() != 1 {
                    return Err(ERR.into());
                }
                if reuse {
                    prompts.push([state_ids, &ids[1..]].concat());
                } else {
                    if !ids.starts_with(state_ids) {
                        return Err(ERR.into());
                    }
                    prompts.push(ids);
                }
            }
        }
        Ok((prompts, cut))
    }

    /// Python's `_packs`.
    fn packs(&self, prompts: &[Vec<u32>], codes: &[Vec<u32>], shared: usize) -> Vec<Vec<usize>> {
        if shared == 0 {
            return (0..prompts.len()).map(|i| vec![i]).collect();
        }
        let mut packs: Vec<Vec<usize>> = Vec::new();
        let mut lengths: Vec<usize> = Vec::new();
        for (i, ids) in prompts.iter().enumerate() {
            let rest = ids.len() - shared;
            let mut with = lengths.clone();
            with.push(rest);
            if packs.is_empty()
                || lengths.iter().sum::<usize>() + rest > self.max_pack_tokens
                || key_rows(&with) > MAX_KEY_ROWS
                || codes[*packs.last().unwrap().last().unwrap()].len() > self.max_row_codes
            {
                packs.push(Vec::new());
                lengths = vec![shared];
            }
            packs.last_mut().unwrap().push(i);
            lengths.push(rest);
        }
        packs
    }

    /// Answer the questions of one /v1/systemone request (Python's `read`).
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read(
        &self,
        chat: &ChatLlm,
        specs: &[(&str, &QuestionSpec)],
        state: &Value,
        read_kwargs: Option<&Map<String, Value>>,
        request_id: &str,
        lora_request: Option<LoraRequest>,
        priority: i32,
        cache_salt: Option<String>,
    ) -> Result<Vec<QuestionRead>, ApiError> {
        // render_state: json.dumps(state, ensure_ascii=False, allow_nan=False)
        let state = dumps(state);
        let mut packed = self.packed_default;
        if let Some(kwargs) = read_kwargs {
            let unknown: Vec<&String> = kwargs.keys().filter(|k| *k != ATTENTION_LAYOUT).collect();
            if !unknown.is_empty() {
                bail_invalid_request!(
                    "read_kwargs: this model takes {ATTENTION_LAYOUT}, not {unknown:?}"
                );
            }
            match kwargs.get(ATTENTION_LAYOUT).and_then(Value::as_str) {
                Some(OWN_QUESTION) => packed = false,
                Some(NO_QUESTIONS) => packed = true,
                Some(other) => bail_invalid_request!(
                    "read_kwargs: {ATTENTION_LAYOUT} is {OWN_QUESTION} or {NO_QUESTIONS}, not '{other}'"
                ),
                None => {}
            }
        }
        let asked = (specs.iter()).map(|(id, s)| self.ask(id, s)).collect::<Result<Vec<_>, _>>()?;
        let (prompts, shared) = self
            .closed_state_token_ids(chat, &state, &asked)
            .map_err(|e| invalid_request!("{e}"))?;
        let shared = if packed { shared } else { 0 };
        for ((id, _), ids) in specs.iter().zip(&prompts) {
            if ids.len() > self.max_input_tokens {
                bail_invalid_request!(
                    "question '{id}': {} prompt tokens exceed the checkpoint's \
                     max_input_tokens={}; a prompt is read in one step and is not truncated",
                    ids.len(),
                    self.max_input_tokens
                );
            }
        }
        let codes: Vec<Vec<u32>> =
            asked.iter().map(|q| self.codes[q.kind][..q.options.len()].to_vec()).collect();
        let packs = self.packs(&prompts, &codes, shared);

        let text = chat.text();
        let mut prepared = Vec::with_capacity(packs.len());
        let mut layouts = Vec::with_capacity(packs.len()); // (ids len, masks, start)
        for (index, pack) in packs.iter().enumerate() {
            let mut params = vllm_text::SamplingParams {
                max_tokens: Some(1),
                temperature: Some(0.0),
                logprob_token_ids: Some(codes[*pack.last().unwrap()].clone()),
                ..vllm_text::SamplingParams::neutral()
            };
            let (ids, masks, start) = if pack.len() > 1 {
                let rests: Vec<&[u32]> = pack.iter().map(|&i| &prompts[i][shared..]).collect();
                let mut ids = prompts[pack[0]][..shared].to_vec();
                rests.iter().for_each(|r| ids.extend_from_slice(r));
                let mut masks = Vec::with_capacity(rests.len());
                let mut acc = shared - 1;
                for r in &rests {
                    acc += r.len();
                    masks.push(acc);
                }
                let start = masks[0];
                let width = pack[..pack.len() - 1].iter().map(|&i| codes[i].len()).max().unwrap();
                let mut scored = vec![vec![-1i32; width]; masks[masks.len() - 1] - start];
                for (&mask, &i) in masks.iter().zip(&pack[..pack.len() - 1]) {
                    for (j, &code) in codes[i].iter().enumerate() {
                        scored[mask - start][j] = code as i32;
                    }
                }
                params.prompt_logprob_token_ids = Some(scored);
                params.prompt_logprob_start = Some(start as u32);
                let mut lengths = vec![Value::from(shared)];
                lengths.extend(rests.iter().map(|r| Value::from(r.len())));
                params.vllm_xargs = Some(HashMap::from([(
                    SEGMENT_LENGTHS.to_owned(),
                    Value::Array(lengths),
                )]));
                masks.pop();
                (ids, masks, start)
            } else {
                let ids = prompts[pack[0]].clone();
                if shared > 0 {
                    params.vllm_xargs = Some(HashMap::from([(
                        SEGMENT_LENGTHS.to_owned(),
                        json!([shared, ids.len() - shared]),
                    )]));
                }
                (ids, Vec::new(), 0)
            };
            layouts.push((ids.len(), masks, start));
            let request = TextRequest {
                request_id: format!("{request_id}-{index}"),
                prompt: Prompt::TokenIds(ids),
                mm_features: None,
                sampling_params: params,
                decode_options: TextDecodeOptions {
                    detokenize: false,
                    ..TextDecodeOptions::default()
                },
                intermediate: false,
                priority,
                cache_salt: cache_salt.clone(),
                prompt_truncation: None,
                add_special_tokens: false,
                data_parallel_rank: None,
                session_id: None,
                kv_hints: None,
                reasoning_parser_kwargs: Default::default(),
                reasoning_ended: None,
                lora_request: lora_request.clone(),
                arrival_time: None,
            };
            prepared.push(
                text.request_processor().prepare(request).map_err(|error| {
                    text_request_error("failed to prepare a decision read", error)
                })?,
            );
        }

        let outputs = future::try_join_all(prepared.into_iter().map(|prepared| async {
            let mut streams = (text.generate_prepared_n(prepared, NonZeroU32::MIN).await)
                .map_err(|error| text_request_error("failed to submit a decision read", error))?;
            let stream = streams.pop().expect("one output stream per sample");
            stream
                .collect_output()
                .await
                .map_err(|error| text_request_error("failed to collect a decision read", error))
        }))
        .await?;

        let mut reads: Vec<Option<QuestionRead>> = (0..asked.len()).map(|_| None).collect();
        for (pi, ((pack, output), (n_ids, masks, start))) in
            packs.iter().zip(&outputs).zip(&layouts).enumerate()
        {
            if let FinishReason::Error(error) = &output.finish_reason {
                return Err(engine_error(error.as_deref()));
            }
            let rows = if masks.is_empty() {
                None
            } else {
                let arr = (output.prompt_token_id_logprobs.as_ref())
                    .ok_or_else(|| server_error!("A packed read returned no prompt row scores"))?;
                Some(decode_rows(arr)?)
            };
            for (k, &i) in pack.iter().enumerate() {
                let logprobs: Vec<f64> = if k < masks.len() {
                    let (row_vals, width) = rows.as_ref().unwrap();
                    let row = masks[k] - start;
                    (0..codes[i].len()).map(|j| row_vals[row * width + j]).collect()
                } else {
                    label_logprobs(output, &codes[i], pi)?
                };
                let t = self.temperature[asked[i].kind];
                let mut probs = softmax(&logprobs.iter().map(|lp| lp / t).collect::<Vec<_>>());
                if asked[i].kind == "noul" {
                    probs.reverse();
                }
                reads[i] = Some(QuestionRead {
                    probs,
                    label_mass: 1.0,
                    input_tokens: if k == 0 { *n_ids } else { 0 },
                    output_tokens: if k == 0 { output.token_ids.len() } else { 0 },
                    cached_tokens: 0,
                    cache_write_tokens: 0,
                    argmax_is_label: true,
                });
            }
        }
        Ok(reads.into_iter().map(|r| r.expect("every question is read")).collect())
    }
}

/// The values (as f64, row-major) and width of a 2-D float prompt-row array.
fn decode_rows(
    arr: &vllm_engine_core_client::protocol::tensor::WireNdArray,
) -> Result<(Vec<f64>, usize), ApiError> {
    use vllm_engine_core_client::protocol::dtype::{Endianness, TensorDtype};
    let width = *arr.shape.get(1).unwrap_or(&0);
    let bytes = (arr.data.as_raw_view())
        .ok_or_else(|| server_error!("prompt row scores are not inline"))?;
    let little = !matches!(arr.dtype.endianness, Endianness::Big);
    let values = match arr.dtype.scalar {
        TensorDtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| {
                let b: [u8; 4] = c.try_into().unwrap();
                f64::from(if little {
                    f32::from_le_bytes(b)
                } else {
                    f32::from_be_bytes(b)
                })
            })
            .collect(),
        TensorDtype::F64 => bytes
            .chunks_exact(8)
            .map(|c| {
                let b: [u8; 8] = c.try_into().unwrap();
                if little {
                    f64::from_le_bytes(b)
                } else {
                    f64::from_be_bytes(b)
                }
            })
            .collect(),
        other => {
            return Err(server_error!("prompt row scores have dtype {other:?}"));
        }
    };
    Ok((values, width))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// `json.dumps(value, ensure_ascii=False)` of CPython 3.12 for each value.
    #[test]
    fn dumps_writes_what_python_writes() {
        let floats = [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (1.5, "1.5"),
            (100.0, "100.0"),
            (0.1, "0.1"),
            (59.9, "59.9"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (2.5e-5, "2.5e-05"),
            (-2.5e-5, "-2.5e-05"),
            (1e-7, "1e-07"),
            (1.5e-10, "1.5e-10"),
            (123e-20, "1.23e-18"),
            (5e-324, "5e-324"),
            (123456.789, "123456.789"),
            (1e15, "1000000000000000.0"),
            (9.999e15, "9999000000000000.0"),
            (1234567890123456.0, "1234567890123456.0"),
            (1e16, "1e+16"),
            (1e17, "1e+17"),
            (1e21, "1e+21"),
            (1.5e300, "1.5e+300"),
            (12345678901234567890.0, "1.2345678901234567e+19"),
            (0.30000000000000004, "0.30000000000000004"),
            (f64::MAX, "1.7976931348623157e+308"),
        ];
        for (value, python) in floats {
            assert_eq!(python_float(value), python, "{value:e}");
        }
        let value = json!({
            "a": [1, 2.0, {"b": null, "c": true, "d": "x\u{e9}\n\"q\""}],
            "e": {},
            "f": [],
            "g": [-7, 9007199254740993_i64, 1e-5],
        });
        assert_eq!(
            dumps(&value),
            "{\"a\": [1, 2.0, {\"b\": null, \"c\": true, \"d\": \"x\u{e9}\\n\\\"q\\\"\"}], \
             \"e\": {}, \"f\": [], \"g\": [-7, 9007199254740993, 1e-05]}"
        );
    }

    /// A float of a request is written back with the digits it came with, as
    /// Python does. About half of all doubles need 17 digits.
    #[test]
    fn floats_survive_reading_and_writing() {
        let mut bits = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..20_000 {
            bits ^= bits << 13;
            bits ^= bits >> 7;
            bits ^= bits << 17;
            let text = python_float((bits >> 11) as f64 / (1_u64 << 53) as f64);
            let read: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(dumps(&read), text);
        }
    }
}
