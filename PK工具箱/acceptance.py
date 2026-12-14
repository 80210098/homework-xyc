import toolbox as t, tables as tab, socket, threading, json, time, http.client
from pathlib import Path
D=Path('../results/toolbox_trial')
work=D/t.stamp()
print('WORK',work)
def run(command,*args,ok=True):
    code=t.main([command,'--auto','--workspace',str(work),*args])
    assert code==int(not ok),command
try:socket.getaddrinfo('offline.invalid',443)
except PermissionError:print('外网解析已拦截')
else:raise AssertionError
source=work/'教师数据'
source.mkdir(parents=True)
train=tab.read(D/'train.csv')[:100]
valid=tab.read(D/'valid.csv')[:40]
test=tab.read(D/'test.csv')
tab.export(source/'test.xlsx',[dict(编号=r['id'].zfill(4),评论=r['review']) for r in test])
run('data')
run('predict')
run('verify')
run('predict','--allow-public')
run('verify')
tab.export(source/'train.csv',train,'gb18030')
tab.export(source/'valid.json',valid)
run('verify',ok=False)
run('data')
run('train','--model','e02',ok=False)
run('train')
run('train')
run('predict','--format','xlsx','--prob','positive','--label-name','情感')
run('verify')
tab.export(work/'wrong.csv',test[::-1])
run('verify','--output',str(work/'wrong.csv'),ok=False)
run('backup','--format','jsonl')
run('verify')
run('train','--model','e02','--approve-e02')
run('predict','--approve-e02','--format','json')
run('verify')
import demo
old=demo.ThreadingHTTPServer.serve_forever
def serve(server):
    def client():
        try:
            con=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=20)
            con.request('POST','/infer',json.dumps({'text':test[0]['review']}),{'Content-Type':'application/json','Origin':'http://'+server.address})
            r=con.getresponse()
            print('网页实测',r.status,r.read())
            server.passed=r.status==200
        finally:server.shutdown()
    threading.Thread(target=client,daemon=True).start()
    old(server)
    assert server.passed
demo.ThreadingHTTPServer.serve_forever=serve
run('web','--no-browser','--approve-e02','--port','0')
print('PASS')
