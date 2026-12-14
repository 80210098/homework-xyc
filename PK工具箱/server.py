"""仅在已配置运行环境的服务器使用。输入目录只放测试文件或 train、valid、test 三份文件。"""
import sys
from pathlib import Path
root=Path.cwd()
import toolbox
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('directory',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--approve-e02',action='store_true')
parser.add_argument('--allow-public',action='store_true')
parser.add_argument('--workspace',type=Path,default=Path('server_runs'))
args,fields=parser.parse_known_args()
source=(root/args.directory).resolve()
dest=(root/args.output).resolve()
if dest.exists() or dest.parent==source or not source.is_dir():parser.error('请检查输入目录，输出须在其他目录且名称未使用')
work=(root/args.workspace).resolve()
common=['--auto','--workspace',str(work),'--data-dir',str(source)]
if args.approve_e02:common+=['--approve-e02','--model','e02']
if args.allow_public:common+=['--allow-public']
def run(cmd,*extra):
    if toolbox.main([cmd,*common,*fields,*extra]):sys.exit(1)
run('data')
w=work/'运行记录'
state=toolbox.load(w/toolbox.load(w/'当前.json')/'state.json')
if len(state['files']) not in (1,3):sys.exit('仅接受一份或三份数据')
if 'train' in state['roles']:run('train')
run('predict','--format',dest.suffix[1:],'--output',str(dest))
run('verify')
