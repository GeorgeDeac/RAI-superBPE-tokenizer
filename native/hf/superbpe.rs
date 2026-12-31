//! Two-stage BPE for inference. The first BPE runs independently on normal
//! pre-tokenizer splits. The second merges their IDs across those splits,
//! before truncation, templates and padding. No text is re-tokenized.
use super::bpe::{BpeTrainer, BPE};
use crate::{Encoding, Model, OffsetType, PreTokenizedString, Result, Token};
use ahash::AHashMap;
use serde::{ser::SerializeStruct, Deserialize, Serialize, Serializer};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::convert::{TryFrom, TryInto};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Definition {
    #[serde(default, rename = "type")]
    kind: Option<String>,
    base: BPE,
    pairs: Vec<(u32, u32)>,
    #[serde(default)]
    id_map: Option<Vec<u32>>,
    #[serde(default)]
    reserved: u32,
    #[serde(default)]
    literal_special_tokens: bool,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "Definition")]
pub struct SuperBPE {
    pub(crate) base: BPE,
    pairs: Vec<(u32, u32)>,
    ranks: AHashMap<(u32, u32), u32>,
    // Indexed by learned rank. IDs presented to callers can have a different order.
    id_map: Vec<u32>,
    surfaces: Vec<String>,
    vocab: AHashMap<String, u32>,
    inverse: Vec<u32>,
    reserved: u32,
    literal_special_tokens: bool,
}

impl TryFrom<Definition> for SuperBPE {
    type Error = String;

    fn try_from(spec: Definition) -> std::result::Result<Self, String> {
        if spec.kind.is_some_and(|kind| kind != "SuperBPE") {
            return Err("Expected SuperBPE model type".into());
        }
        Self::new(
            spec.base,
            spec.pairs,
            spec.id_map,
            spec.reserved,
            spec.literal_special_tokens,
        )
        .map_err(|e| e.to_string())
    }
}

impl Serialize for SuperBPE {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut state = serializer.serialize_struct("SuperBPE", 6)?;
        state.serialize_field("type", "SuperBPE")?;
        state.serialize_field("base", &self.base)?;
        state.serialize_field("pairs", &self.pairs)?;
        let map = self
            .id_map
            .iter()
            .enumerate()
            .any(|(i, &id)| i != id as usize)
            .then_some(&self.id_map);
        state.serialize_field("id_map", &map)?;
        state.serialize_field("reserved", &self.reserved)?;
        state.serialize_field("literal_special_tokens", &self.literal_special_tokens)?;
        state.end()
    }
}

struct Link {
    id: u32,
    prev: usize,
    next: usize,
}

type Queue = BinaryHeap<Reverse<(u32, usize)>>;

impl SuperBPE {
    /// Each pair addresses the base vocabulary and previous pairs in learned order.
    pub fn new(
        base: BPE,
        pairs: Vec<(u32, u32)>,
        id_map: Option<Vec<u32>>,
        reserved: u32,
        literal_special_tokens: bool,
    ) -> Result<Self> {
        let cutoff: u32 = base.get_vocab_size().try_into()?;
        let size = cutoff
            .checked_add(pairs.len().try_into()?)
            .ok_or("SuperBPE vocabulary too large")?;
        if cutoff == 0 || reserved > cutoff || base.dropout.unwrap_or(0.0) != 0.0 {
            return Err(
                "Expected a nonempty deterministic BPE with a valid reserved prefix".into(),
            );
        }
        if reserved > 0
            && (base.ignore_merges || base.merges.values().any(|&(_, out)| out < reserved))
        {
            return Err("Base BPE can produce reserved IDs".into());
        }
        let id_map = id_map.unwrap_or_else(|| (0..size).collect());
        if id_map.len() != size as usize {
            return Err("SuperBPE id_map length does not match vocabulary".into());
        }
        let mut inverse = vec![u32::MAX; size as usize];
        let mut surfaces: Vec<String> = Vec::with_capacity(size as usize);
        let mut vocab = AHashMap::with_capacity(size as usize);
        let mut ranks = AHashMap::with_capacity(pairs.len());
        let mut phrase_bytes = 0usize;
        for i in 0..size {
            let id = id_map[i as usize];
            if id >= size || inverse[id as usize] != u32::MAX || (i < reserved && id != i) {
                return Err("SuperBPE id_map must be a permutation preserving reserved IDs".into());
            }
            inverse[id as usize] = i;
            let surface = if i < cutoff {
                base.id_to_token(i)
                    .ok_or("SuperBPE requires dense base IDs")?
            } else {
                let (a, b) = pairs[(i - cutoff) as usize];
                if a < reserved
                    || b < reserved
                    || a >= i
                    || b >= i
                    || ranks.insert((a, b), i).is_some()
                {
                    return Err(format!("Invalid or duplicate SuperBPE pair at rank {i}").into());
                }
                let (l, r) = (&surfaces[a as usize], &surfaces[b as usize]);
                // Bound expansion of a maliciously nested pair list.
                phrase_bytes = phrase_bytes.saturating_add(l.len()).saturating_add(r.len());
                if phrase_bytes > 256 * 1024 * 1024 || l.len() + r.len() > 1024 * 1024 {
                    return Err("SuperBPE phrase expansion limit exceeded".into());
                }
                format!("{l}{r}")
            };
            if surface.is_empty() || vocab.insert(surface.clone(), id).is_some() {
                return Err(format!("Empty or duplicate SuperBPE surface at rank {i}").into());
            }
            surfaces.push(surface);
        }
        Ok(Self {
            base,
            pairs,
            ranks,
            id_map,
            surfaces,
            vocab,
            inverse,
            reserved,
            literal_special_tokens,
        })
    }

    fn enqueue(&self, links: &[Link], i: usize, heap: &mut Queue) {
        if let Some(left) = links.get(i) {
            if let Some(right) = links.get(left.next) {
                if let Some(&rank) = self.ranks.get(&(left.id, right.id)) {
                    heap.push(Reverse((rank, i)));
                }
            }
        }
    }

    // Replacing a pair only changes its two outside edges. Leftmost ties
    // are broken by the original index, which survives every replacement.
    fn reduce(&self, ids: &[u32], mut emit: impl FnMut(usize, usize, u32, u32)) {
        let mut links: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| Link {
                id,
                prev: i.wrapping_sub(1),
                next: i + 1,
            })
            .collect();
        let mut heap = Queue::new();
        for i in 0..links.len() {
            self.enqueue(&links, i, &mut heap);
        }
        while let Some(Reverse((rank, i))) = heap.pop() {
            let j = links[i].next;
            if j >= links.len()
                || (links[i].id, links[j].id)
                    != self.pairs[rank as usize - self.base.get_vocab_size()]
            {
                continue;
            }
            let next = links[j].next;
            links[i].id = rank;
            links[i].next = next;
            links[j].next = usize::MAX;
            if let Some(node) = links.get_mut(next) {
                node.prev = i;
            }
            self.enqueue(&links, links[i].prev, &mut heap);
            self.enqueue(&links, i, &mut heap);
        }
        let mut i = 0;
        while i < links.len() {
            let node = &links[i];
            // Tokens added after model construction live beyond the model IDs.
            let output = self
                .id_map
                .get(node.id as usize)
                .copied()
                .unwrap_or(node.id);
            emit(i, node.next, node.id, output);
            i = node.next;
        }
    }

    fn compose(
        &self,
        first: Encoding,
        kind: OffsetType,
        word_idx: Option<u32>,
        type_id: u32,
    ) -> Encoding {
        let groups = first.get_word_ids();
        let offsets = first.get_offsets();
        let mut output = Vec::with_capacity(first.len());
        let mut word = word_idx.unwrap_or(0);
        self.reduce(first.get_ids(), |start, end, rank, id| {
            let row = if kind == OffsetType::None {
                (id, String::new(), (0, 0), None, 0)
            } else {
                let piece = self
                    .surfaces
                    .get(rank as usize)
                    .unwrap_or(&first.get_tokens()[start]);
                (
                    id,
                    piece.clone(),
                    (offsets[start].0, offsets[end - 1].1),
                    Some(word),
                    type_id,
                )
            };
            output.push(row);
            if word_idx.is_none() && end < groups.len() && groups[end - 1] != groups[end] {
                word += 1;
            }
        });
        output.into_iter().collect()
    }
}

impl Model for SuperBPE {
    type Trainer = BpeTrainer;

    fn encode_pretokenized(
        &self,
        mut input: PreTokenizedString,
        word_idx: Option<u32>,
        type_id: u32,
        kind: OffsetType,
    ) -> Result<Encoding> {
        self.base.tokenize_in_pretokenized(&mut input)?;
        let first = input.into_encoding(word_idx, type_id, kind)?;
        Ok(self.compose(first, kind, word_idx, type_id))
    }

    fn literal_special_tokens(&self) -> bool {
        self.literal_special_tokens
    }

    fn tokenize(&self, sequence: &str) -> Result<Vec<Token>> {
        let first = self.base.tokenize(sequence)?;
        let ids: Vec<_> = first.iter().map(|t| t.id).collect();
        let mut out = Vec::with_capacity(first.len());
        self.reduce(&ids, |start, end, rank, id| {
            out.push(Token {
                id,
                value: self.surfaces[rank as usize].clone(),
                offsets: (first[start].offsets.0, first[end - 1].offsets.1),
            });
        });
        Ok(out)
    }
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }
    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inverse
            .get(id as usize)
            .map(|&i| self.surfaces[i as usize].clone())
    }
    fn get_vocab(&self) -> HashMap<String, u32> {
        self.vocab.iter().map(|(s, &id)| (s.clone(), id)).collect()
    }
    fn get_vocab_size(&self) -> usize {
        self.vocab.len()
    }
    fn save(&self, folder: &Path, prefix: Option<&str>) -> Result<Vec<PathBuf>> {
        let file = folder.join(prefix.map_or_else(
            || "superbpe.json".to_string(),
            |p| format!("{p}-superbpe.json"),
        ));
        std::fs::write(&file, serde_json::to_vec(self)?)?;
        Ok(vec![file])
    }
    fn get_trainer(&self) -> Self::Trainer {
        self.base.get_trainer()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        models::ModelWrapper, pre_tokenizers::whitespace::WhitespaceSplit, AddedToken, Tokenizer,
    };
    fn base() -> BPE {
        BPE::builder()
            .vocab_and_merges(
                AHashMap::from_iter([
                    ("<c>".to_string(), 0),
                    ("a".to_string(), 1),
                    ("b".to_string(), 2),
                ]),
                vec![],
            )
            .build()
            .unwrap()
    }
    use std::iter::FromIterator;

    #[test]
    fn crosses_splits_and_serializes() {
        let model = SuperBPE::new(
            base(),
            vec![(1, 2), (3, 1)],
            Some(vec![0, 4, 1, 2, 3]),
            1,
            true,
        )
        .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(WhitespaceSplit));
        tok.add_special_tokens([AddedToken::from("<c>", true)])
            .unwrap();
        let json = tok.to_string(false).unwrap();
        let reloaded = Tokenizer::from_bytes(&json).unwrap();
        assert!(reloaded.get_encode_special_tokens());
        let row = reloaded.encode("a b a b", false).unwrap();
        assert_eq!(row.get_ids(), &[2, 2]);
        assert_eq!(row.get_offsets(), &[(0, 3), (4, 7)]);
        assert_eq!(row.get_word_ids(), &[Some(0), Some(1)]);
        assert_eq!(
            reloaded.encode_fast("a b a", false).unwrap().get_ids(),
            &[3]
        );
        assert_eq!(reloaded.id_to_token(3).as_deref(), Some("aba"));
        assert_eq!(reloaded.token_to_id("aba"), Some(3));
        assert_eq!(reloaded.get_vocab_size(false), 5);
    }

    #[test]
    fn leftmost_and_stale_edges() {
        let model = SuperBPE::new(base(), vec![(1, 1), (3, 1), (2, 3)], None, 1, true).unwrap();
        for (s, ids) in [
            ("aaa", vec![4]),
            ("baaaa", vec![5, 3]),
            ("baaa", vec![2, 4]),
            ("", vec![]),
        ] {
            let got: Vec<_> = model
                .tokenize(s)
                .unwrap()
                .into_iter()
                .map(|t| t.id)
                .collect();
            assert_eq!(got, ids);
        }
        let wrapper: ModelWrapper =
            serde_json::from_str(&serde_json::to_string(&model).unwrap()).unwrap();
        assert_eq!(wrapper, ModelWrapper::SuperBPE(model));
    }

    #[test]
    fn rejects_invalid_rules_and_layouts() {
        for pairs in [
            vec![(1, 0)],
            vec![(3, 2)],
            vec![(1, 2), (1, 2)],
            vec![(1, 1), (1, 3), (3, 1)],
        ] {
            assert!(SuperBPE::new(base(), pairs, None, 1, true).is_err());
        }
        for order in [vec![0, 1], vec![0, 1, 1], vec![1, 0, 2], vec![0, 2, 3]] {
            assert!(SuperBPE::new(base(), vec![], Some(order), 1, true).is_err());
        }
    }
}
