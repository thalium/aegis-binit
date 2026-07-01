```
docker build -f public/Dockerfile -t binit-public:latest .
docker save binit-public:latest | gzip > binit-public.tar.gz
scp binit-public.tar.gz user@vm:/tmp/
```

```
gunzip -c /tmp/binit-public.tar.gz | docker load
```

docker build -f public/Dockerfile -t garfield1002/binit:latest .
docker push  garfield1002/binit:latest
