import offline_guard,time,shutil
from pathlib import Path
t=time.monotonic()
import engine as e
D=Path('../results/toolbox_trial')
D.mkdir(exist_ok=False)
for name in ['train','valid']:shutil.copyfile('../data/'+name+'.csv',D/(name+'.csv'))
shutil.copyfile('../PK_rehearsal/input.csv',D/'test.csv')
out=D/'native'
out.mkdir()
e.train(e.d.read(D/'train.csv'),e.d.read(D/'valid.csv'),out,False)
print('训练完成秒',time.monotonic()-t)
u=time.monotonic()
e.d.write(D/'pred.csv',e.predict(out,e.d.read(D/'test.csv')))
print('预测完成秒',time.monotonic()-u)
