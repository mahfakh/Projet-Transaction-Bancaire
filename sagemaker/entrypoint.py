import sys
from gunicorn.app.wsgiapp import run

if __name__=="__main__":
    args=sys.argv[1:]
    if args and args[0]=="serve": args=args[1:]
    sys.argv=["gunicorn","--bind","0.0.0.0:8080","--workers","1",
              "--threads","4","--timeout","60","--access-logfile","-",
              "--error-logfile","-","serve:app",*args]
    run()
