from typing import Callable, Literal
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import numpy as np
from IPython.display import display
from collections import defaultdict


def unique_values_check(path: Path, scan_features_info: dict[str, Literal['number_check', 'cat_check', 'date_check']]) -> list[dict]:
    path_list = list(path.glob("*.csv"))
    feature_set = list(scan_features_info.keys())
    check_results = []
    
    datasets = []

    print('Выполняется подготовка...')

    for file_path in tqdm(path_list):
        df = pd.read_csv(file_path, sep=";", low_memory=False)
        df['current_timestamp'] = file_path.stem
        datasets.append(df[feature_set + ['current_timestamp']])

    print('Подготовка выполнена!')
    print('Выполняется проверка...')

    grouped_data = pd.concat(datasets).reset_index(drop=True)

    for current_feature, current_check_type in tqdm(scan_features_info.items()):

        if current_check_type == 'number_check':
            current_check_result = perform_number_check(grouped_data, current_feature)
        elif current_check_type == 'cat_check':
            current_check_result = perform_cat_check(grouped_data, current_feature)
        else:
            current_check_result = perform_dt_check(grouped_data, current_feature)

        check_results.append(
            {
                'feature': current_feature,
                'check_type': current_check_type,
                'check_result': current_check_result
            }
        )

    return check_results


def perform_number_check(grouped_data: pd.DataFrame, feature: str) -> tuple:
    values = grouped_data[feature]
    numeric_values = pd.to_numeric(values, errors="coerce")
    non_numeric = values[values.notna() & numeric_values.isna()].unique()

    return len(non_numeric) == 0, tuple(non_numeric)


def perform_cat_check(grouped_data: pd.DataFrame, feature_name: str) -> list:
    df_result = grouped_data.groupby(feature_name).agg(
        first_appearance=("current_timestamp", "min"),
        count=(feature_name, "size")
    ).reset_index()

    df_result["percentage"] = df_result["count"] / grouped_data[feature_name].count() * 100

    return list(df_result.itertuples(index=False, name=None))


def perform_dt_check(grouped_data: pd.DataFrame,feature_name: str) -> tuple:
    data = grouped_data[['current_timestamp', feature_name]].copy()
    data = data.dropna(subset=[feature_name])
    data[feature_name] = pd.to_datetime(data[feature_name], errors='coerce')
    only_dates = data[feature_name].notna().all()
    data = data.dropna(subset=[feature_name])
    can_exceed = (data[feature_name] > pd.to_datetime(data['current_timestamp'])).any()

    return can_exceed, only_dates


def display_unique_values_check_result(check_results: list[dict]):

    for current_check_dict in check_results:
        current_feature = current_check_dict['feature']
        current_check_type = current_check_dict['check_type']
        current_check_result = current_check_dict['check_result']
        result = defaultdict(list)

        if current_check_type == 'number_check':
            only_numbers, other_values = current_check_result
            result['Встречаются только цифры'].append('Да' if only_numbers else 'Нет')
            result['Значения помимо цифр'].append('-' if only_numbers else ", ".join(other_values))
        elif current_check_type == 'cat_check':
            for item in current_check_result:
                item_value, item_first_timestamp, count, percentage = item
                result['Значение'].append(item_value)
                result['Впервые встречается'].append(item_first_timestamp)
                result['Количество наблюдений'].append(count)
                result['Доля, %'].append(f'{percentage:.2f} %')
        else:
            can_exceed, only_dates = current_check_result
            result['Признак может превышать текущую дату'].append("Да" if can_exceed else 'Нет')
            result['Встречаются только даты'].append("Да" if only_dates else 'Нет')

        df_to_display = pd.DataFrame(result)

        if 'Количество наблюдений' in df_to_display.columns:
            df_to_display = df_to_display.sort_values(by='Количество наблюдений', ascending=False)

        
        display(df_to_display.style.set_caption(f"Результаты проверки признака {current_feature}"))


def nan_check(path: Path, features: list[str]):
    path_list = list(path.glob("*.csv"))
    datasets = []

    print('Выполняется подготовка...')

    for file_path in tqdm(path_list):
        df = pd.read_csv(file_path, sep=";", low_memory=False)
        datasets.append(df)

    grouped_data = pd.concat(datasets).reset_index(drop=True)

    print('Подготовка выполнена!')
    print('Выполняется проверка...')

    result = defaultdict(list)

    for feature in features:
        number_of_nans = grouped_data[feature].isna().sum()
        percent_of_nans = number_of_nans / len(grouped_data) * 100
        result['Название признака'].append(feature)
        result['Число пропусков среди всех снимков'].append(number_of_nans)
        result['% пропусков среди всех снимков'].append(f'{percent_of_nans:.4f}%')

    return pd.DataFrame(result)


def shift_check(path: Path, selected_features: list[str], data_preprocess: Callable[[pd.DataFrame], pd.DataFrame] | None = None):
    path_list = list(path.glob("*.csv"))
    datasets = []
    result = defaultdict(list)

    print('Выполняется подготовка...')

    for file_path in tqdm(path_list):
        df = pd.read_csv(file_path, sep=";", low_memory=False)
        datasets.append(df[["uas_account_id"] + selected_features])

    all_data = pd.concat(datasets).reset_index()

    print('Подготовка выполнена!')
    print('Выполняется проверка...')

    if data_preprocess is not None: all_data = data_preprocess(all_data)

    for feature in tqdm(selected_features):
        counts = all_data.dropna(subset=[feature]).groupby("uas_account_id")[feature].nunique()
        clients_changed = (counts > 1).sum()
        clients_with_data = len(counts)

        percentage =  clients_changed / clients_with_data * 100 if clients_with_data > 0 else 0

        result["Название признака"].append(feature)
        result["Число клиентов с изменениями"].append(clients_changed)
        result["Число клиентов с данными"].append(clients_with_data)
        result["Доля клиентов с изменениями, %"].append(f'{percentage:.2f}%')

    return pd.DataFrame(result).sort_values(by="Число клиентов с изменениями", ascending=False)


def collect_all_dfs(path: Path) -> tuple:
    path_list = sorted(list(path.glob("*.csv")))
    datasets = []

    for file_path in tqdm(path_list):
        df = pd.read_csv(file_path, sep=";", low_memory=False)
        df['current_timestamp'] = pd.to_datetime(file_path.stem)
        datasets.append(df)

    return pd.concat(datasets), path_list


def prepare_collected_data(collected_data: pd.DataFrame):
    collected_data = collected_data.copy()
    collected_data['passport_type'] = collected_data['passport_type'].eq('Паспорт РФ').map({
        True: 'Да',
        False: 'Нет'
    })
    collected_data['region'] = collected_data['region'].fillna('unknown')
    collected_data['number_type'] = collected_data['number_type'].fillna('unknown')
    collected_data['blocking_date'] = pd.to_datetime(collected_data['blocking_date'])
    return collected_data


def group_data(collected_data: pd.DataFrame):
    return (
        collected_data
            .sort_values(['uas_account_id', 'current_timestamp'])
            .reset_index(drop=True)
            .groupby('uas_account_id', sort=False)
    )


def all_timestamps_before_horizon(timestamps: list[Path], horizon: pd.Timestamp):
    transformed_timestamps = {
        pd.Timestamp(path.stem)
        for path in timestamps
        if pd.Timestamp(path.stem) <= horizon
    }

    timestamps_index = pd.DatetimeIndex(sorted(transformed_timestamps))
    return timestamps_index


class HorizonError(Exception):
    pass


def create_churn(df: pd.DataFrame, horizon: pd.Timestamp) -> pd.DataFrame:
    if df['current_timestamp'].min() > horizon:
        raise HorizonError("Minimum timestamp is greater than horizon")

    if df.shape[0] == 1: 
        df['churn'] = 1
        return df

    next_timestamp = df['current_timestamp'].shift(-1)

    df['churn'] = (next_timestamp > df['current_timestamp'] + pd.Timedelta(days=96))
    df.loc[next_timestamp.isna(), 'churn'] = True
    df = df[df['current_timestamp'] <= horizon].copy()
    df['churn'] = df['churn'].astype(int)

    return df


def calculate_diff_features(df: pd.DataFrame, features: set[str]) -> pd.DataFrame:
    df_return = df.copy()

    for feature in features:
        if df_return.shape[0] == 1:
            df_return[f'total_diff_{feature}'] = 0
            df_return[f'prev_diff_{feature}'] = 0
        else:
            df_return[f'total_diff_{feature}'] = (
                df[feature] - df[feature].iloc[0]
            )

            df_return[f'prev_diff_{feature}'] = (
                df[feature].diff().fillna(0)
            )

    return df_return


def calculate_shift_features(df: pd.DataFrame, features: set[str]):
    df_return = df.copy()
    
    for feature in features:
        df_return[f'total_shifts_{feature}'] = df[feature].ne(df[feature].shift()).cumsum() - 1

    return df_return


def calculate_prev_blocking_date(df: pd.DataFrame) -> pd.DataFrame:
    df_return = df.copy()
    df_return['days_since_last_blocking'] = (df['current_timestamp'] - df['blocking_date']).dt.days

    return df_return


def calculate_absence_presence(
    df: pd.DataFrame,
    index: pd.DatetimeIndex
) -> pd.DataFrame:

    df_return = df.copy()

    positions = index.get_indexer(df_return['current_timestamp'])  # type: ignore
    row_numbers = np.arange(df.shape[0])

    df_return['absence_periods'] = positions - positions[0] - row_numbers
    df_return['presence_periods'] = row_numbers + 1

    return df_return


def construct_train_set_consequitive_churn_3m(
    path: Path, 
    output_filename: str, 
    horizon: pd.Timestamp,
    add_diff_features: set,
    add_shift_features: set
):

    print('Выполняется подготовка...')

    collected_dfs, path_list = collect_all_dfs(path)
    timestamps_index = all_timestamps_before_horizon(path_list, horizon)
    prepared_dfs = prepare_collected_data(collected_dfs)
    grouped_data = group_data(prepared_dfs)

    print('Подготовка завершена!')
    print('Выполняется слияние...')

    result = defaultdict(list)
    currently_itered_clients = 0
    chunks_created = 0
    chunk_size = 10000

    for current_client_id, current_client_df in tqdm(grouped_data):
        current_copy_df = current_client_df.copy()

        current_copy_df['uas_account_id'] = current_client_id

        try:
            current_copy_df = create_churn(current_copy_df, horizon)
            current_copy_df = calculate_absence_presence(current_copy_df, timestamps_index)
            current_copy_df = calculate_diff_features(current_copy_df, add_diff_features)
            current_copy_df = calculate_shift_features(current_copy_df, add_shift_features)
            current_copy_df = calculate_prev_blocking_date(current_copy_df)

        except HorizonError:
            continue
        
        for column in current_copy_df.columns:
            result[column].extend(current_copy_df[column].tolist())

        currently_itered_clients += 1

        if currently_itered_clients >= chunk_size:
            df_chunk = pd.DataFrame(result)
            df_chunk.to_csv(
                output_filename,
                sep=';',
                index=False,
                mode='w' if (chunks_created == 0) else 'a',
                header=(chunks_created == 0)
            )
            chunks_created += 1
            result = defaultdict(list)
            currently_itered_clients = 0

    if result and result['uas_account_id']:
        df_chunk = pd.DataFrame(result)
        df_chunk.to_csv(
            output_filename,
            sep=';',
            index=False,
            mode='a',
            header=False
        )


def passport_type_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df['passport_type'] = df['passport_type'].apply(lambda x: 'Да' if x in ['Паспорт РФ', 'Паспорт иностранного г-на', 'Да'] else 'Нет')
    return df