import offline_guard
import argparse,datetime,hashlib,json,shutil,sys,time,traceback,os
from pathlib import Path
import tables as tab
from tables import require

def stamp():return datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def load(p):return json.loads(p.read_text(encoding='utf8'))
def ask(title,default=''):
    if a.auto:return default
    return input(f'{title} [回车采用 {default}] > ').strip() or default
def choose(title,items,default):
    if a.auto:
        require(default in items,'无法自动判断 '+title)
        return default
    print(title,'  '.join(f'{i}. {v}' for i,v in enumerate(items,1)))
    while True:
        x=ask('请输入编号',str(items.index(default)+1) if default in items else '请指定')
        if x.isdigit() and 1<=int(x)<=len(items):return items[int(x)-1]
def files():
    return {p.name:digest(p) for p in sorted(source.iterdir()) if p.is_file() and not p.name.startswith('~$') and p.suffix.lower() in '.csv .tsv .xlsx .xls .xlsm .json .jsonl .ndjson'.split()}
def parse(name,role):
    data=tab.read(source/name)
    keys=list(data[0])
    print('\n',role,name,len(data),'条')
    def field(title,aliases,arg,optional=False):
        default=arg or next((k for s in aliases.split() for k in keys if k.lower()==s),'-' if optional else None)
        return choose(title,keys+(['-'] if optional else []),default)
    txt=field('评论列','review text content comment sentence 评论 评论内容 文本 内容 评价',a.text)
    idx=field('ID 列（- 表示从 1 编号）','id review_id index uid 编号 序号 样本id',a.id,True)
    require(idx!=txt,'文本和编号不能同列')
    print('首条文本预览',data[0][txt][:60])
    if role!='test':
        lab=field('标签列','label sentiment target y 标签 类别 情感 极性',a.label)
        require(lab not in (idx,txt),'标签列选错')
        values=sorted({r[lab].strip() for r in data})
        require('' not in values and len(values)<=2 and (role!='train' or len(values)==2),'训练需两类，验证需有效标签，请检查标签列')
        mapping={}
        for v in values:
            default='1' if v.lower() in ('1','1.0','positive','pos','好评','正面','正向','积极','正') else '0' if v.lower() in ('0','0.0','-1','negative','neg','差评','负面','负向','消极','负') else None
            if a.positive is not None:default=str(int(v==a.positive))
            mapping[v]=choose('原标签 '+v+' 对应（0 负面，1 正面）',['0','1'],default)
        require(len(set(mapping.values()))==len(values),'两类映射重复')
        print('标签映射',mapping)
    rows=[]
    seen=set()
    for i,x in enumerate(data,1):
        key=x[idx] if idx!='-' else str(i)
        require(key.strip() and key not in seen and x[txt].strip(),f'{name} 第 {i} 条 ID 为空、重复或评论为空')
        seen.add(key)
        row=dict(id=key,review=x[txt])
        if role!='test':row['label']=mapping[x[lab].strip()]
        rows.append(row)
    return rows
def prepare():
    f=files()
    require(f,'请把教师文件放到 '+str(source.resolve()))
    mode=choose('发放方式',['仅测试','训练、验证、测试'],'仅测试' if len(f)==1 else '训练、验证、测试')
    roles={}
    for role,aliases in [('test','test 测试 预测'),('train','train 训练'),('valid','valid val dev 验证 开发')]:
        opts=[x for x in f if x not in roles.values()]
        hits=[x for x in opts if any(s in Path(x).stem.lower() for s in aliases.split())]
        require(opts,'文件不足，请检查数据目录')
        roles[role]=choose('选择 '+dict(test='测试集',train='训练集',valid='验证集')[role],opts,opts[0] if len(opts)==1 else hits[0] if len(hits)==1 else None)
        if mode=='仅测试':break
    require(len(set(f[x] for x in roles.values()))==len(roles),'不同划分文件内容完全相同')
    rows={k:parse(v,k) for k,v in roles.items()}
    if 'train' in rows:
        n=len({r['review'] for r in rows['train']}&{r['review'] for r in rows['valid']})
        if n:print('提醒，训练和验证存在相同文本',n,'种，请复核教师划分，未删除或重排')
    print('请核对',roles)
    require(ask('确认上述文件及标签正确？Y 继续，N 退出','Y').upper()=='Y','已取消')
    require(files()==f,'文件有变化，请重新执行 02')
    token=hashlib.sha256(json.dumps([f,roles,rows],ensure_ascii=False).encode()).hexdigest()
    case=work/token
    case.mkdir(exist_ok=True)
    if not (case/'state.json').exists():
        save(case/'state.json',dict(files=f,roles=roles,rows=rows,models={}))
    save(current,token)
    print('检查通过。下一步', '03 重新训练' if 'train' in rows else '04 预测，默认原版快照')
def output_spec():
    ext=choose('导出类型',['csv','xlsx','json','jsonl','tsv'],a.format)
    spec=[a.id_name,a.label_name,a.conf_name,a.neg,a.pos,a.prob,a.encoding]
    print('输出列',spec[:3],'负面、正面',spec[3:5],'confidence 表示预测类别置信度，positive 表示正面概率')
    if ask('按以上格式导出？输入 N 自定义','Y').upper()=='N':
        spec=[ask(t,v) for t,v in zip(['ID 列名（- 省略）','标签列名','概率列名（- 省略）','负面输出值','正面输出值'],spec)]
        spec+=[choose('概率含义',['confidence','positive'],a.prob),choose('CSV 编码',['utf-8','utf-8-sig','gb18030'],a.encoding)]
    names=[x for x in spec[:3] if x!='-']
    require(spec[1]!='-' and len(set(names))==len(names) and spec[3]!=spec[4],'表头重复、缺少标签或标签值重复')
    return ext,spec
def render(pred,test,spec):
    idx,lab,conf,neg,pos,prob,enc=spec
    rows=[]
    for r,x in zip(pred,test,strict=True):
        y,c=r['label'],r['confidence']
        require(r['id']==x['id'] and y in (0,1) and .5<=c<=1,'ID、标签或置信度异常')
        row={}
        if idx!='-':row[idx]=x['id']
        row[lab]=y if (neg,pos)==('0','1') else (neg,pos)[y]
        if conf!='-':row[conf]=c if y or prob=='confidence' else 1-c
        rows.append(row)
    return rows
def approve():
    require(a.approve_e02 or ask('E02 使用字符特征与本次训练参考库。教师明确许可后输入 YES','N')=='YES','未确认 E02 许可，请选原生头')
def execute():
    global source,current,work
    work=Path(a.workspace)
    source=Path(a.data_dir) if a.data_dir else work/'教师数据'
    source.mkdir(parents=True,exist_ok=True)
    work=work/'运行记录'
    work.mkdir(exist_ok=True,parents=True)
    current=work/'当前.json'
    cmd=a.command
    if cmd=='check':
        import openpyxl,xlrd,engine
        engine.check()
        engine.init()
        print('加载通过，Excel',openpyxl.__version__,xlrd.__version__,'剩余磁盘 %.1f GB'%(shutil.disk_usage('.').free/1e9))
        if current.exists():
            s=load(work/load(current)/'state.json')
            for name in s['models'].values():engine.verify(Path('results')/name)
        return
    if cmd=='data':return prepare()
    require(current.exists(),'请先运行 02 检查教师数据')
    case=work/load(current)
    state=case/'state.json'
    s=load(state)
    require(hashlib.sha256(json.dumps([s['files'],s['roles'],s['rows']],ensure_ascii=False).encode()).hexdigest()==case.name,'数据记录已损坏，请恢复备份')
    require(files()==s['files'],'教师目录已变化，请重新运行 02')
    rows=s['rows']
    models=s['models']
    if cmd=='verify':
        require(s.get('last'),'本次尚无成功预测，请先执行 04 或 07')
        r=load(case/s['last'])
        p=Path(a.output or r['path'])
        tab.validate(p,render(r['pred'],rows['test'],r['spec']))
        print('验收通过',p.resolve(),r['model'],digest(p))
        return
    if cmd=='train':
        require('train' in rows,'仅测试集模式无需训练，请运行 04')
        model=choose('native 原生头（推荐），e02 需授权',['native','e02'],a.model or 'native')
        if model=='e02':approve()
        import engine
        if model not in models:
            out=Path('results')/(model+'_'+stamp())
            out.mkdir()
            engine.train(rows['train'],rows['valid'],out,model=='e02')
            models[model]=out.name
        else:
            engine.verify(Path('results')/models[model])
            print('相同数据已训练，复用已校验模型')
        s['active']=model
        s.pop('last',None)
        save(state,s)
        print('当前模型',models[model],'下一步 04')
        return
    key='native' if cmd=='backup' else a.model or s.get('active','native')
    if 'train' in rows:
        require(key in models,'请先用 03 训练本批次 '+key+' 模型')
        if key=='e02':approve()
        folder=Path('results')/models[key]
    else:
        require(key=='native','只有测试集时不能构建教师 E02 参考库')
        public=a.allow_public or ask('回车使用未微调原版。仅教师明确允许公开预演原生头时输入 YES','N')=='YES'
        key='full' if public else 'original'
        folder=Path('results')/key
    print('使用模型',folder)
    if cmd=='web':
        import engine,demo
        engine.verify(folder)
        sys.argv=['demo.py','--run',folder.name,'--port',str(a.port)]+(['--no-browser'] if a.no_browser else [])
        return demo.main()
    ext,spec=output_spec()
    name=key+'_'+stamp()
    p=Path(a.output) if a.output else Path(a.workspace)/'预测结果'/(name+'.'+ext)
    require(p.suffix=='.'+ext and not p.exists(),'输出扩展名错误或文件已存在，请换新名称')
    p.parent.mkdir(exist_ok=True,parents=True)
    s.pop('last',None)
    save(state,s)
    import engine
    pred=engine.predict(folder,rows['test'])
    expected=render(pred,rows['test'],spec)
    tab.export(p,expected,spec[-1])
    tab.validate(p,expected)
    s['last']=name+'.json'
    save(case/s['last'],dict(model=folder.name,path=str(p),spec=spec,pred=pred))
    save(state,s)
    print('已导出，请运行 05 核验',p.resolve())

class Tee:
    def __init__(self,stream,log):self.stream,self.log=stream,log
    def write(self,v):
        self.log.write(v)
        self.log.flush()
        return self.stream.write(v)
    def flush(self):self.stream.flush()
    def __getattr__(self,k):return getattr(self.stream,k)
def main(argv=None):
    global a
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices='check data train predict verify web backup'.split())
    for k in ['auto','approve-e02','allow-public','no-browser']:parser.add_argument('--'+k,action='store_true')
    for k in ['text','id','label','positive','data-dir','output']:parser.add_argument('--'+k)
    for k,v in dict(workspace='.',id_name='id',label_name='label',conf_name='confidence',neg='0',pos='1',port='18765').items():parser.add_argument('--'+k.replace('_','-'),default=v)
    parser.add_argument('--model',choices=['native','e02'])
    parser.add_argument('--format',choices='csv xlsx json jsonl tsv'.split(),default='csv')
    parser.add_argument('--encoding',choices=['utf-8','utf-8-sig','gb18030'],default='utf-8')
    parser.add_argument('--prob',choices=['confidence','positive'],default='confidence')
    a=parser.parse_args(argv)
    log=Path(a.workspace)/'日志'/(stamp()+'_'+a.command+'.log')
    log.parent.mkdir(exist_ok=True,parents=True)
    old=sys.stdout,sys.stderr
    start=time.monotonic()
    with log.open('x',encoding='utf8') as file:
        sys.stdout,sys.stderr=[Tee(x,file) for x in old]
        try:
            print('离线模式，日志',log.resolve(),'首次加载请耐心等待')
            execute()
            print('执行成功')
            return 0
        except KeyboardInterrupt:
            print('用户停止')
            return 1
        except Exception as e:
            traceback.print_exc(file=file)
            print('操作失败',e,'\n请关闭占用文件的 Excel 或演示窗口，核对文件后重试。详情见',log.resolve())
            return 1
        finally:
            print('本次耗时 %.2f 秒'%(time.monotonic()-start))
            sys.stdout,sys.stderr=old
if __name__=='__main__':sys.exit(main())
