#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# python "${PROJECT_ROOT}/code/new_train_densenet169_BA_fmri.py" --db hcp_aging
# python "${PROJECT_ROOT}/code/eval.py" --db hcp_aging --base_path /home/yren/code/BA_fmri/analysis
# python "${PROJECT_ROOT}/code/new_train_densenet169_BA_fmri.py" --db quanta
# python "${PROJECT_ROOT}/code/eval.py" --db quanta --base_path /home/yren/code/BA_fmri/analysis
# python "${PROJECT_ROOT}/code/new_train_densenet169_BA_fmri.py" --db mix

# python "${PROJECT_ROOT}/code/new_train_densenet169_BA_fmri.py" --db bhb_quasiraw --epochs 25
# python "${PROJECT_ROOT}/code/eval.py" --db bhb_quasiraw --base_path /home/yren/code/BA_fmri/analysis --test_db quanta
# python "${PROJECT_ROOT}/code/eval.py" --db bhb_quasiraw --base_path /home/yren/code/BA_fmri/analysis --test_db hcp_aging

# python "${PROJECT_ROOT}/code/new_train_densenet169_BA_fmri.py" --db bhb_quasiraw_balanced --epochs 40
# python "${PROJECT_ROOT}/code/eval.py" --db bhb_quasiraw_balanced --base_path /home/yren/code/BA_fmri/analysis --test_db quanta
# python "${PROJECT_ROOT}/code/eval.py" --db bhb_quasiraw_balanced --base_path /home/yren/code/BA_fmri/analysis --test_db hcp_aging

# python "${PROJECT_ROOT}/code/new_train_densenet169_BA_fmri.py" --db bhb_quasiraw_balanced_all --epochs 40
# python "${PROJECT_ROOT}/code/new_train_densenet169_BA_fmri.py" --db bhb_quasiraw_balanced_all_6_18 --epochs 40
# python "${PROJECT_ROOT}/code/new_train_densenet169_BA_fmri.py" --db bhb_quasiraw_balanced_all_6_35 --epochs 40

# python "${PROJECT_ROOT}/code/new_train_densenet169_BA_fmri.py" --db bhb_quasiraw_balanced_all_35_70 --epochs 40
python "${PROJECT_ROOT}/code/train_densenet169_paper_aligned.py" --db bhb_quasiraw_balanced_all --out_dir /home/yren/code/BA_fmri/analysis_paper_aligned
