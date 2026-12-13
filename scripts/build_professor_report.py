from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'pdf'
OUT.mkdir(parents=True, exist_ok=True)
doc = fitz.open()
navy = (0.08, 0.18, 0.27)
teal = (0.0, 0.40, 0.42)

def page(title, subtitle, sections):
    p = doc.new_page(width=595, height=842)
    p.draw_rect(fitz.Rect(0, 0, 595, 12), color=None, fill=teal)
    p.insert_text((48, 57), 'TCAMS | PROJECT REVIEW', fontsize=10, color=teal)
    y = 83
    r = p.insert_textbox(fitz.Rect(48, y, 547, y+70), title, fontsize=21, fontname='hebo', color=navy)
    assert r >= 0
    y += 77
    r = p.insert_textbox(fitz.Rect(48, y, 547, y+42), subtitle, fontsize=11, color=navy)
    assert r >= 0
    y += 53
    for heading, body in sections:
        p.insert_text((48, y), heading, fontsize=13, fontname='hebo', color=teal)
        y += 12
        rect = fitz.Rect(48, y, 547, 770)
        remaining = p.insert_textbox(rect, body, fontsize=11, lineheight=1.35, color=navy)
        assert remaining >= 0, heading
        y += rect.height - remaining + 24
    p.draw_line((48, 790), (547, 790), color=(0.8, 0.85, 0.86))
    p.insert_text((48, 811), 'Professor-facing summary | Recorded repository results | 1 December 2026', fontsize=8, color=navy)
    p.insert_text((530, 811), str(len(doc)), fontsize=9, color=navy)

page('Smarter antimalarial\nhit confirmation',
     'Problem: confirm more promising compounds with a limited follow-up testing budget.', [
    ('A useful prioritization result',
     'Among the neural model\'s highest-ranked 20% of held-out candidates, 74.1% passed both follow-up checks. Across the candidate pool, 40.7% passed both. This corresponds to 1.82x enrichment (scaffold-bootstrap 95% interval: 1.60x to 2.08x).'),
    ('What the project delivers',
     'A molecular outcome predictor, a hidden-result assay simulator, an adaptive purchasing scheduler, fixed-route comparisons, and reproducible analysis reports. The prediction stage met its prespecified acceptance checks.'),
    ('Why learning from new results matters',
     'At 800 additional assay units, the full scheduler confirmed 246.8 hits on average across five seeds, versus 239.4 for the better model-ranked fixed route. Compared with the same adaptive policy without retraining, retraining added 16.2 hits.'),
    ('Interpretation',
     'The clearest strengths are compound prioritization and updating predictions as measurements arrive. The adaptive scheduler did not meet its separate predefined success target; detailed comparisons are retained in the appendix. These are historical computational results, not prospective laboratory validation.'),
])

page('From molecules to\ntesting decisions',
     'A transparent pipeline using chemical features, measured outcomes, and explicit assay costs.', [
    ('1. Prepare and separate the data',
     'The public GSK TCAMS collection contains 13,519 rows. Structure cleaning yields 13,461 unique molecules; 3,473 meet the main potency and measurement requirements. Chemical scaffold groups are kept separate across development, training, calibration, and evaluation. The candidate pool contains 695 molecules, including 283 both-pass hits.'),
    ('2. Predict four possible outcomes',
     'RDKit produces 2,048 fingerprint bits; known 3D7 potency supplies one more input. A feedforward network with 64 hidden units predicts both fail, HepG2 only, Dd2 only, and both pass. Three networks form each ensemble; the delivered static predictor averages five ensembles. Partial-result training uses observed measurements without inventing missing answers.'),
    ('3. Allocate the testing budget',
     'The scheduler ranks untouched compounds by both-pass probability divided by expected route cost. For a compound with one purchased pass, it ranks the conditional chance of passing the remaining assay per unit cost. It buys batches of 32 actions, reserves about 10% for exploration, and retrains after results arrive. Testing stops after any failure.'),
    ('4. Evaluate two distinct questions',
     'Static evaluation measures prediction quality. Replay evaluation measures confirmed hits at matched spending, including starting training and calibration labels. The primary setting charges one unit per assay. Protocols, checksums, scaffold separation, and simulator checks support reproducibility.'),
])

page('Appendix: performance\nand scope',
     'Key comparisons are retained so the summary can be assessed in context.', [
    ('Held-out static predictor comparison',
     'Model                         Dd2 AUC   HepG2 AUC   Joint Brier   Top-20% precision\n'
     'Neural network            0.735         0.767             0.589              74.1%\n'
     'Random forest             0.672         0.806             0.584              69.1%\n'
     'Logistic regression      0.733         0.766             0.599              70.5%\n\n'
     'Higher AUC and precision are better; lower Brier is better. The neural network has no consistent overall advantage over the simpler models.'),
    ('Scheduler comparison: mean hits across five seeds',
     'Additional assays        Better fixed route        Full adaptive scheduler\n'
     '100                               40.0                              30.6\n'
     '200                               74.0                              71.2\n'
     '400                             136.2                            142.0\n'
     '800                             239.4                            246.8\n\n'
     'Success required a positive mean difference and an advantage in at least four of five seeds at five of eight nonzero budgets. The full neural method qualified at two of eight. Adaptive first-assay choice showed no clear advantage over a retrained HepG2-first policy.'),
    ('Boundaries of the evidence',
     'Dd2 pass means recorded inhibition >=80%; HepG2 pass means recorded inhibition <=20%. HepG2 is a cell-line counterscreen, not proof of human safety. Results apply to the selected TCAMS population with known 3D7 potency >=6.3. Five runs share one candidate pool. No new molecules or new laboratory results are reported.'),
    ('Sources and next steps',
     'Sources: reports/MODEL_CARD.md; reports/data_audit.json; SCHEDULER_RESULTS.md; PROTOCOL.md; SCHEDULER_PROTOCOL.md.\nNext steps: test transfer to independent data and compare improved predictors at matched budgets. Molecular generation is a proposed extension requiring new evaluation and a solution for unknown 3D7 potency.'),
])

target = OUT / 'PROJECT_REPORT_PROFESSOR.pdf'
doc.save(target)
for i, p in enumerate(doc):
    p.get_pixmap(matrix=fitz.Matrix(1, 1)).save(ROOT / 'tmp' / 'pdfs' / f'professor_page_{i+1}.png')
print(target)
print('Pages:', len(doc))

