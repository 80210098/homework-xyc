import csv,json,io,math
from pathlib import Path
def require(ok,msg):
    if not ok:raise ValueError(msg)
def decode(p):
    b=p.read_bytes()
    for enc in (['utf-16'] if b[:2] in [b'\xff\xfe',b'\xfe\xff'] else ['utf-8-sig','gb18030','big5']):
        try:return b.decode(enc)
        except UnicodeError:pass
    raise ValueError('编码无法识别，另存为 UTF-8 CSV 再试')
def cell(v):
    if v is None:return ''
    if isinstance(v,float) and v.is_integer():return str(int(v))
    return str(v)
def read(p):
    ext=p.suffix.lower()
    if ext in ['.json','.jsonl','.ndjson']:
        text=decode(p)
        try:r=json.loads(text)
        except json.JSONDecodeError:r=[json.loads(v) for v in text.splitlines() if v.strip()]
        if isinstance(r,dict):r=next((v for v in r.values() if isinstance(v,list)),[r])
        require(r and all(isinstance(x,dict) for x in r),'JSON 应为对象数组或每行一个对象')
        keys=list(dict.fromkeys(k for x in r for k in x))
        data=[[x.get(k) for k in keys] for x in r]
    else:
        if ext in ['.xlsx','.xlsm']:
            import openpyxl
            w=openpyxl.load_workbook(p,read_only=True,data_only=True)
            data=list(w.worksheets[0].values)
            w.close()
        elif ext=='.xls':
            import xlrd
            s=xlrd.open_workbook(str(p)).sheet_by_index(0)
            data=[s.row_values(i) for i in range(s.nrows)]
        else:
            text=decode(p)
            head=text.splitlines()[0]
            sep=max([',','\t',';'],key=head.count)
            data=list(csv.reader(io.StringIO(text,newline=''),delimiter=sep,strict=True))
        require(len(data)>1,'文件应有表头和数据')
        keys=data.pop(0)
    keys=[cell(k).strip() for k in keys]
    require(all(keys) and len(set(keys))==len(keys),'存在空白或重复列名，请检查第一行')
    require(all(len(row)==len(keys) for row in data),'存在空行或行列数不一致，请检查分隔符、引号')
    return [dict(zip(keys,map(cell,row))) for row in data]
def export(p,rows,encoding='utf-8'):
    k=list(rows[0])
    if p.suffix=='.xlsx':
        import openpyxl
        w=openpyxl.Workbook()
        s=w.active
        for i,row in enumerate([k]+[list(r.values()) for r in rows],1):
            for j,v in enumerate(row,1):
                c=s.cell(i,j,v)
                if isinstance(v,str):c.data_type='s'
        w.save(p)
    elif p.suffix=='.json':
        p.write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False),encoding='utf8')
    elif p.suffix=='.jsonl':
        p.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows),encoding='utf8')
    else:
        with p.open('x',encoding=encoding,newline='') as f:
            w=csv.DictWriter(f,k,delimiter='\t' if p.suffix=='.tsv' else ',')
            w.writeheader()
            w.writerows(rows)
def validate(p,expected):
    rows=read(p)
    require(len(rows)==len(expected),'预测行数异常')
    for i,(a,b) in enumerate(zip(rows,expected),1):
        require(list(a)==list(b), '表头或顺序不匹配')
        for k,v in b.items():
            require((abs(float(a[k])-v)<1e-10 if isinstance(v,float) else a[k]==str(v)),f'第 {i} 条 {k} 与预测不符')
    print('通过：行数、列顺序和全部导出值一致，共',len(rows),'条')
