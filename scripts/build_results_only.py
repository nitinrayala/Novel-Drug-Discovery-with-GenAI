from pathlib import Path
import fitz

root = Path(__file__).resolve().parents[1]
out = root / 'output/pdf/PROJECT_RESULTS.pdf'
out.parent.mkdir(parents=True, exist_ok=True)
doc = fitz.open()
ink, teal, pale = (0.08, .17, .25), (0, .39, .42), (.93, .97, .97)

def text(p, x, y, w, h, value, size=11, bold=False, color=ink):
    result = p.insert_textbox(fitz.Rect(x,y,x+w,y+h), value,
        fontsize=size, fontname='hebo' if bold else 'helv', color=color, lineheight=1.3)
    assert result >= 0, value

def page(title, subtitle):
    p = doc.new_page(width=595,height=842)
    p.draw_rect(fitz.Rect(0,0,595,10),color=None,fill=teal)
    text(p,44,35,510,20,'TCAMS / ANTIMALARIAL SCREENING',10,True,teal)
    text(p,44,69,510,48,title,25,True)
    text(p,44,119,510,45,subtitle,11)
    return p

def table(p,y,widths,headers,rows):
    rowh=30
    x0=44
    for i,row in enumerate([headers]+rows):
        yy=y+i*rowh
        p.draw_rect(fitz.Rect(x0,yy,551,yy+rowh),color=None,
                    fill=teal if i==0 else (pale if i%2 else (1,1,1)))
        x=x0
        for w,cell in zip(widths,row):
            text(p,x+7,yy+8,w-12,21,str(cell),9,i==0,(1,1,1) if i==0 else ink)
            x+=w

p=page('Prediction results',
       'Held-out evaluation: 695 compounds across 400 scaffold families.\nStatic scores use calibrated predictions averaged across five runs.')
for x,w,big,label in [(44,161,'74.1%','Top-20% precision'),(217,161,'1.82x','Both-pass enrichment'),(390,161,'40.7%','Candidate base rate')]:
    p.draw_rect(fitz.Rect(x,181,x+w,273),color=None,fill=pale)
    text(p,x+12,194,w-24,47,big,27,True,teal)
    text(p,x+12,243,w-24,22,label,10)
text(p,44,295,507,28,'Comparison with baseline models',14,True)
table(p,333,[165,94,109,139],
      ['Model','Dd2 AUC','HepG2 AUC','Top-20% precision'],[
      ['Joint neural network','0.735','0.767','74.1%'],
      ['Random forest','0.672','0.806','69.1%'],
      ['Logistic regression','0.733','0.766','70.5%'],
      ['Training class prior','0.500','0.500','Tied scores']])
text(p,44,498,507,35,'Higher AUC and precision are better. Top-20% precision is the fraction passing both assays within the highest-ranked fifth.',10)
text(p,44,552,507,25,'Measured outcome',14,True)
text(p,44,588,507,112,
     'The predictor met its prespecified acceptance checks. No consistent overall neural-network advantage over the simpler models was established.',11)

p=page('Purchasing results',
       'Hidden-result replay: 695 candidates, including 283 both-pass hits.\nMean confirmed hits across five seeds; one unit per follow-up assay.')
text(p,44,177,507,27,'Confirmed hits at each budget',14,True)
table(p,214,[117,137,133,120],
      ['Extra assays','Better fixed route','Full scheduler','Difference'],[
      ['100','40.0','30.6','-9.4'],['200','74.0','71.2','-2.8'],
      ['400','136.2','142.0','+5.8'],['600','194.0','198.0','+4.0'],
      ['800','239.4','246.8','+7.4'],['1,000','274.8','279.8','+5.0'],
      ['1,200','283.0','283.0','0.0'],['1,390','283.0','283.0','0.0']])
text(p,44,497,507,45,
     'Budgets are additional to charged starting training and calibration assays. Within each seed, methods have the same starting cost. The reference is the better model-ranked fixed test order at each budget.',9)
text(p,44,556,507,25,'What changed the outcome?',14,True)
text(p,44,591,507,80,
     'At 800 extra assays, retraining added 16.2 mean hits versus the adaptive policy without retraining. With a frozen model, adaptive test selection yielded 8.8 fewer hits than the better fixed route. Adaptive first-test choice showed no clear benefit over the retrained HepG2-first policy.',11)
text(p,44,675,507,65,
     'Success criterion: not met. The full neural method qualified at 2 of 8 budgets; 5 were required. Qualification required a positive mean difference and an advantage in at least 4 of 5 seeds.',11,True)
text(p,44,744,507,39,
     'Historical computational evaluation only. HepG2 pass is not evidence of human safety; results do not establish performance on arbitrary molecules.',8)

doc.save(out)
for i,p in enumerate(doc):
    p.get_pixmap(matrix=fitz.Matrix(1.3,1.3)).save(root / f'tmp/pdfs/results_page_{i+1}.png')
print(out)
print(f'{len(doc)} pages')

