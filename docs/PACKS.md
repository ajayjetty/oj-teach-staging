# Add-on packs

A pack is a separately installed Python package that adds tasks without changing the core. A pack can hold its own task folders, trained models, settings, test sets and playbooks, under its own license.

```toml
[project.entry-points."oj_teach.packs"]
my-task = "my_pack:task_path"
```

```python
from pathlib import Path

def task_path() -> Path:
    return Path(__file__).parent / "tasks" / "my-task"
```

After installing the pack, use its task by name:

```bash
oj-teach --task my-task evaluate
```

## The boundary

- A pack may import `oj_teach`. The core never imports a pack by name.
- A pack's `task.json` must record its dataset's rights, including commercial use and resale of a trained model.
- Check that a dataset's license permits your use before selling anything trained on it.
