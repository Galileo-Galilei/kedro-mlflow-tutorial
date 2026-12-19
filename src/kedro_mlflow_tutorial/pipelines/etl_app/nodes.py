"""This application emulates a real ETL: it gathers the raw data from several
sources, *without cleaning it*, and separates what the end user of the model
will send at prediction time (the ``instances``) from what only exists for past
data (the ``labels``, here the price of the shuttles).
"""

import pandas as pd


def create_raw_table(
    shuttles: pd.DataFrame, companies: pd.DataFrame, reviews: pd.DataFrame
) -> pd.DataFrame:
    """Joins the raw sources on their keys, and does nothing else: the cleaning is
    the job of the ml application, because it must be applied identically at
    training and at inference time.

    Args:
        shuttles: Raw data for shuttles, with their price.
        companies: Raw data for the companies which own the shuttles.
        reviews: Raw data for the reviews of the shuttles.

    Returns:
        One row per shuttle with all the raw columns.
    """
    raw_table = shuttles.merge(reviews, left_on="id", right_on="shuttle_id").drop(
        columns="shuttle_id"
    )
    raw_table = raw_table.merge(
        companies.rename(columns={"id": "company_id"}), on="company_id"
    )
    return raw_table


def create_instances(raw_table: pd.DataFrame) -> pd.DataFrame:
    """The instances are what the end user sends to get a prediction: everything
    but the price."""
    return raw_table.drop(columns="price")


def create_labels(raw_table: pd.DataFrame) -> pd.DataFrame:
    """The labels are only available for past data. They keep the shuttle ``id``
    and are in the same order as the instances."""
    return raw_table[["id", "price"]]
