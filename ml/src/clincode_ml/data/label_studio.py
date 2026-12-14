"""Convert a Label Studio JSON export into the annotated-document JSONL.

Labeling config used (paste into the Label Studio project):
<View>
  <Labels name="label" toName="text">
    <Label value="condition"/><Label value="procedure"/>
    <Label value="medication"/><Label value="anatomy"/>
  </Labels>
  <Text name="text" value="$text"/>
  <Choices name="assertion" toName="text" perRegion="true" required="true">
    <Choice value="present"/><Choice value="absent"/><Choice value="possible"/>
    <Choice value="conditional"/><Choice value="historical"/><Choice value="family"/>
  </Choices>
</View>

Import tasks as {"data": {"text": <deid_text>, "document_id": "<id>"}}.
python -m clincode_ml.data.label_studio export.json data/annotation/gold.jsonl
"""
import json
import sys

from .gold import write_jsonl


def convert(tasks: list[dict]) -> list[dict]:
    docs = []
    for task in tasks:
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue
        result = anns[-1]["result"]  # latest submitted annotation
        spans, choices = {}, {}
        for r in result:
            v = r.get("value", {})
            if r.get("type") == "labels":
                spans[r["id"]] = {
                    "start": v["start"],
                    "end": v["end"],
                    "label": v["labels"][0],
                }
            elif r.get("type") == "choices" and r.get("from_name") == "assertion":
                choices[r["id"]] = v["choices"][0]
        missing = [rid for rid in spans if rid not in choices]
        if missing:
            raise ValueError(
                f"task {task['data'].get('document_id')}: {len(missing)} entities "
                "have no assertion choice - finish them in Label Studio"
            )
        ents = [{**s, "assertion": choices[rid]} for rid, s in spans.items()]
        docs.append(
            {
                "document_id": str(task["data"]["document_id"]),
                "text": task["data"]["text"],
                "entities": sorted(ents, key=lambda e: e["start"]),
            }
        )
    return docs


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    with open(argv[0], encoding="utf-8") as f:
        docs = convert(json.load(f))
    write_jsonl(argv[1], docs)
    print(f"wrote {len(docs)} annotated documents -> {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
