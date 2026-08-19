# CLOVA Speech protocol

Copy the current official `nest.proto` from the
[Naver Cloud CLOVA Speech streaming guide](https://api.ncloud-docs.com/docs/ai-application-service-clovaspeech-grpc)
and save it as `proto/nest.proto`.

Generate Python modules with:

```bash
python scripts/generate_clova_proto.py
```

The generated files and provider proto are intentionally excluded from this
repository. This project does not copy protocol files from another application.
