from deepeval.synthesizer import Synthesizer
from deepeval.models import GPTModel
import json

evaluation_model = GPTModel(
    model="gpt-4o-mini"
)

synthesizer = Synthesizer(model=evaluation_model)

goldens = synthesizer.generate_goldens_from_docs(
    document_paths=["labour.pdf"],
    include_expected_output=True
)

dataset = [
    {
        "question": g.input,
        "expected_answer": g.expected_output
    }
    for g in goldens
]

with open("dataset.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=4, ensure_ascii=False)

print(f"Generated {len(goldens)} goldens")