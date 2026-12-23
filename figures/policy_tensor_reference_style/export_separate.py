#!/usr/bin/env python3
"""Export the existing synthetic fields separately without in-figure footers."""
import json
from pathlib import Path
import plot_reference_style as source

out = Path(__file__).resolve().parent / 'separate'
out.mkdir(exist_ok=True)
fields = source.build_fields()
for kind in ['K', 'B']:
    fig = source.plt.figure(figsize=(6.3, 5.9))
    source.panel(fig, [.01, .13, .85, .839], [.908, .318, .024, .452],
                 kind, fields[kind])
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(out / (kind + '_tensor.' + extension), dpi=400)
    source.plt.close(fig)
    print('Exported ' + kind, flush=True)
(out / 'metadata.json').write_text(json.dumps({
    'data_type': 'synthetic_illustration',
    'trained_model_used': False,
    'source_script': '../plot_reference_style.py',
    'source_metadata': '../metadata.json',
    'in_figure_data_label': False,
    'changes': 'Separate panels; remove captions and footers; retain original fields and styling.'
}, indent=2) + '\n')
