"""Human-readable tokenizer names shared by the CLI, benchmarks and figures.

Model IDs are stable keys for file paths, Python calls and archived evidence.
A training recipe and a splitting rule are properties of a tokenizer. Neither
of them identifies the algorithm.
"""
from dataclasses import dataclass

BUDGETS = {"A": (64, 32), "B": (80, 16), "C": (88, 8)}
SPLITS = {"baseline": "standard", "digits": "digits", "hyphen": "hyphens", "both": "digits + hyphens"}
MIXES = {"quota": "65% Romanian", "ro70": "70% Romanian", "ro48": "47.5% Romanian"}
RELEASE = "ro70-baseline"
X_KEYS = ("x-fixed", "x-learned", "x-adaptive", "x-parallel")
B96 = "quota-both-B"
COVERAGE = (B96 + "-reuse", B96 + "-unicode")


@dataclass(frozen=True)
class Label:
    title: str
    mixture: str = ""
    split: str = ""

    @property
    def detail(self):
        return " · ".join(filter(None, (self.mixture, self.split)))

    @property
    def text(self):
        return " · ".join(filter(None, (self.title, self.detail)))


def _catalog():
    labels = {
        "x-fixed": Label("SuperBPE+ X"),
        "x-learned": Label("SuperBPE+ X learned"),
        "x-adaptive": Label("SuperBPE+ X adaptive"),
        "x-parallel": Label("SuperBPE+ X parallel"),
        "lab-bpe-32k-aug5": Label("Lab BPE 32,768", "5% stripped copies"),
        "lab-bpe-32k-noaug": Label("Lab BPE 32,768", "no augmentation"),
        "lab-bpe-64k-aug5": Label("Lab BPE 64,512", "5% stripped copies"),
        "lab-unigram-32k-aug5": Label("Lab Unigram 32,768", "5% stripped copies"),
        "lab-rowiki-bpe32k": Label("Lab BPE 32,768", "full Wikipedia refit"),
        "rai-300m-bpe-32k": Label("RAI Lab 300M", "released BPE 32,768"),
        "neurograf-80k": Label("Neurograf 80k", "original"),
        "neurograf-80k-mapped": Label("Neurograf 80k", "Romanian normalization"),
        "eurollm-9b": Label("EuroLLM 9B"),
        "gemma-3-4b-pt": Label("Gemma 3 4B"),
        "gemma-2-256k": Label("RoGemma 2 9B", "OpenLLM-Ro"),
        "llama-3-8b": Label("Llama 3 8B"),
        "llama-3.1-128k": Label("RoLlama 3.1 8B", "OpenLLM-Ro"),
        "qwen2.5-7b": Label("Qwen 2.5 7B"),
        "qwen3-152k": Label("Qwen 3 8B"),
        "mistral-tekken-131k": Label("Mistral Nemo", "Tekken"),
        "salamandra-2b-256k": Label("Salamandra 2B"),
    }
    for mix in ("ro48", "ro70"):
        for size in (64, 96, 128):
            key = f"bpe-{size}k-{mix}"
            labels[key] = Label(f"BPE {size}k", MIXES[mix], "standard")
            labels["early-" + key] = Label(f"Early BPE {size}k", MIXES[mix], "standard")
    for rule, split in SPLITS.items():
        for size in (32, 96):
            labels[f"pilot-{size}k-{rule}"] = Label(f"Pilot BPE {size}k", "Wikipedia", split)
        for mix in ("quota", "ro70"):
            key = f"{mix}-{rule}"
            title = "BPE 96k (released)" if key == RELEASE else "BPE 96k"
            labels[key] = Label(title, MIXES[mix], split)
            if rule in ("baseline", "both"):
                labels[key + "-BPE"] = labels[key]
                for letter in BUDGETS:
                    labels[f"{key}-{letter}"] = Label(f"SuperBPE {letter}", MIXES[mix], split)
    labels["bpe-96k-ro70"] = labels[RELEASE]
    for key in COVERAGE:
        labels[key] = Label(f"SuperBPE B {key.rsplit('-', 1)[-1].title()}", MIXES["quota"], SPLITS["both"])
    return labels


_CATALOG = _catalog()


def label_for(name: str) -> Label:
    """Get the tokenizer identity independently of model embedding initialization."""
    return _CATALOG[name.removesuffix("-composed")]


def initialization(name: str) -> str:
    """Embedding initialization for a language-model run."""
    if name in X_KEYS:
        return "Structured"
    return "Composed" if name.endswith("-composed") else "Random"


def display_name(name: str) -> str:
    """Readable name for a catalog ID or archived run key, including composition."""
    suffix = " · composed embeddings" if name.endswith("-composed") else ""
    return label_for(name).text + suffix
