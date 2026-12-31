# Rune Infer workspace

## Items

| Item | Purpose |
| --- | --- |
| `RESTful API` collection | One request per response shape, with saved responses; its description lists the models that answer it and the other routes and inputs that give the same shape. **Worker Management** talks to a worker directly. |
| `WebSocket API` collection | The live dialogue session at `/v1/live/sessions`. |
| `RESTful API` spec | OpenAPI 3.1 description of the same routes. |
| `restful-api` mock | Answers from the spec, so clients can run without Infer. |

## Environments

| Environment | Start it with | `base_url` |
| --- | --- | --- |
| Development | `bash scripts/dev.sh` | `http://127.0.0.1:4202` |
| Stage | `docker compose up --build -d --wait` in `apps/master` | `http://127.0.0.1:4202` |
| Production | `apps/master/docker-compose.prod.yml` | Placeholder. Set the real origin locally. |

Development and Stage use the same port, so run one at a time. Set `api_key` to the master key and
`worker_api_key` to the worker key as local values. Never commit them.

## Mock

```sh
postman collection run "postman/collections/RESTful API" --use-mock "{{base_url}} mock:postman/mocks/restful-api"
```

The mock gives one fixed answer per route. Tests for a specific `/v1/inference` task, and requests that
need a file you choose, therefore fail against it.

Send `x-mock-response-code: 404` to pick another documented response.

## After changing a route

Update the spec, regenerate the mock, then update the request and its examples in the same change.

```sh
postman spec lint "postman/specs/RESTful API/index.yaml" --issueType syntax
postman mock generate "postman/specs/RESTful API/index.yaml" --update postman/mocks/restful-api
postman collection lint "postman/collections/RESTful API"
postman environment lint postman/environments
```

Do not run the whole collection against a real worker unattended: it contains install and uninstall requests.
