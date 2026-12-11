"""Синхронизация локального реестра с MLflow (отдельная необязательная зависимость).
Локальные транзакции SQLite остаются источником истины для обслуживания.
"""
import json
from pathlib import Path
from src.service.system import connect, active, load_model, STATE


def sync():
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    path=STATE.resolve()/'mlflow.sqlite'
    mlflow.set_tracking_uri('sqlite:///'+str(path))
    mlflow.set_registry_uri('sqlite:///'+str(path))
    mlflow.set_experiment('hotel-cancellation-risk')
    client=MlflowClient(); name='hotel-cancellation-risk'
    with connect() as db:
        rows=list(db.execute('SELECT * FROM versions')); current=active(db)
        mapping={}
        for row in rows:
            version=row['version']; meta=json.loads(row['metadata'])
            existing=[r for r in client.search_model_versions(f"name='{name}'") if r.tags.get('local_version')==version] if _exists(client,name) else []
            if existing:
                mapping[version]=existing[0].version; continue
            with mlflow.start_run(run_name=version):
                mlflow.set_tags({'local_version':version,'sha256':meta['sha256']})
                model=load_model(db,version)
                mlflow.log_params({k:str(v) for k,v in model['model'].get_params().items()})
                mlflow.log_metrics({k:meta[k] for k in ('old_auc','new_auc','old_brier','new_brier') if k in meta})
                mlflow.log_dict(meta,'provenance.json')
                info=mlflow.sklearn.log_model(model,artifact_path='model',registered_model_name=name)
                mv=str(info.registered_model_version)
                client.set_model_version_tag(name,mv,'local_version',version); mapping[version]=mv
        client.set_registered_model_alias(name,'champion',mapping[current])
    print(mapping)


def _exists(client,name):
    return any(m.name==name for m in client.search_registered_models())

if __name__=='__main__': sync()
