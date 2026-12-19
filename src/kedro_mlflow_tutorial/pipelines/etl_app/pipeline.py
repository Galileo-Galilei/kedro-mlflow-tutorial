from kedro.pipeline import Pipeline, node

from .nodes import create_instances, create_labels, create_raw_table


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=create_raw_table,
                inputs=["shuttles", "companies", "reviews"],
                outputs="raw_table",
                name="create_raw_table",
                tags=["etl_instances", "etl_labels"],
            ),
            node(
                func=create_instances,
                inputs="raw_table",
                outputs="instances",
                name="create_instances",
                tags=["etl_instances"],
            ),
            node(
                func=create_labels,
                inputs="raw_table",
                outputs="labels",
                name="create_labels",
                tags=["etl_labels"],
            ),
        ]
    )
