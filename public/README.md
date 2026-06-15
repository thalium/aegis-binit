```
docker build -f public/Dockerfile -t binit-public:latest .
docker save binit-public:latest | gzip > binit-public.tar.gz
scp binit-public.tar.gz user@vm:/tmp/
```

```
gunzip -c /tmp/binit-public.tar.gz | docker load
```