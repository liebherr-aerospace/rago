# Elasticsearch / OpenSearch (BM25 retriever)

The **BM25 retriever** (`BM25Retriever` and the hybrid retrievers using it) indexes the documents in an
[OpenSearch](https://opensearch.org) or [Elasticsearch](https://www.elastic.co/elasticsearch) server through the
[`opensearch-py`](https://docs.opensearch.org/latest/clients/python-low-level/) client (installed with `uv sync`).

>Note: The server is **only** needed for BM25. Vector retrievers (e.g. `VectorIndexRetriever`, used by `examples/run_quick_exp.py`) work without it.

## 1. Run a server

Use an existing server of your team, or start a local single-node one with Docker
([Docker installation](https://docs.docker.com/get-docker/)).

**OpenSearch** (recommended, native client)

    Official guides: [OpenSearch quickstart](https://docs.opensearch.org/latest/getting-started/quickstart/) and
    [Docker installation](https://docs.opensearch.org/latest/install-and-configure/install-opensearch/docker/).

    ```bash
    docker run -d --name opensearch -p 9200:9200 \
      -e "discovery.type=single-node" \
      -e "DISABLE_SECURITY_PLUGIN=true" -e "DISABLE_INSTALL_DEMO_CONFIG=true" \
      opensearchproject/opensearch:latest
    ```

**Elasticsearch**

    Official guides: [local development quickstart](https://www.elastic.co/docs/deploy-manage/deploy/self-managed/local-development-installation-quickstart)
    and [Docker installation](https://www.elastic.co/docs/deploy-manage/deploy/self-managed/install-elasticsearch-docker-basic).

    ```bash
    docker run -d --name elasticsearch -p 9200:9200 \
      -e "discovery.type=single-node" -e "xpack.security.enabled=false" \
      docker.elastic.co/elasticsearch/elasticsearch:<version>
    ```

Check that the server answers:

```bash
curl http://localhost:9200
```

> Warning: Disabling security is for local development only. For a shared server, follow the security sections of the  official guides above.

## 2. Configure RAGO

```bash
export OPENSEARCH_URL="http://localhost:9200"      # or your server URL
export OPENSEARCH_INDEX_NAME="rago_xp"             # index created by RAGO if it does not exist
```

The index is created with a custom BM25 similarity whose `k1` and `b` parameters come from the retriever config
(see [Retriever Methods](../usage_guide/rag/retriever.md) and the official
[similarity settings](https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity)).
