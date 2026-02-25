#!/usr/bin/env python
# coding: utf-8

# # Разработка модели МО, которая предскажет вероятность снижения покупательской активности клиента в следующие три месяца

# **Цель** - спрогнозировать для интернет-магазина «В один клик» снижения покупательской активности текущих клиентов клиента в следующие три месяца.
# 
# **План:**
# 
# 1. Загрузка данных
# 
# 
# 2. Предобработка данных
# 
# 
# 3. Исследовательский анализ данных
#     * анализ каждой таблицы
#     * отбор клиентов с покупательской активностью не менее трёх месяцев
# 
# 
# 4. Объединение таблиц
#     * объединение таблиц market_file.csv, market_money.csv, market_time.csv
#     * формирование в итоговой таблице отдельных столбцов для каждого периода с выручкой и временем на сайте
# 
# 
# 5. Корреляционный анализ
#     * корреляционный анализ признаков в количественной шкале
#     * выводы о мультиколлинеарности, ее устранение при необходимости
# 
# 
# 6. Обучение и отбор лучшей модели с использованием пайплайнов
#     * использование во время подготовки данных ColumnTransformer
#     * обработка количественных и категориальныъ признаков
#     * обучение четырех моделей: KNeighborsClassifier(), DecisionTreeClassifier(), LogisticRegression() и  SVC()
#     * отбор гиперпараметров
#     * отбор лучшей модели
# 
# 
# 7. Анализ важности признаков
#     * оценка важности признаков для лучшей модели
#     * построение графика важности с помощью метода SHAP
#     * выводы о значимости признаков
# 
# 
# 8. Сегментация покупателей
#     * сегментация покупателей, используя результаты моделирования и данные о прибыльности покупателей
#     * предложения об увеличении покупательской активности для одной из групп покупателей
#     * графическое и аналитическое исследование группы покупателей
#     * предложения об увеличении покупательской активности для одного из сегментов покупателей
#     * выводы о сегментах
# 
# 
# 9. Общий вывод
# 
# 
# ***Описание данных:***
# * market_file.csv - данные о поведении покупателя на сайте, о коммуникациях с покупателем и его продуктовом поведении.
# * market_money.csv - данныме о выручке, которую получает магазин с покупателя, то есть сколько покупатель всего потратил за период взаимодействия с сайтом.
# * market_time.csv - данные о времени (в минутах), которое покупатель провёл на сайте в течение периода.
# * money.csv - данныме о среднемесячной прибыли продавца за последние 3 месяца: какую прибыль получает магазин от продаж каждому покупателю.

# ***Импорты:***

# In[1]:


get_ipython().system('pip install phik -q')
get_ipython().system('pip install shap -q')
get_ipython().system('pip install --upgrade shap -q')
get_ipython().system('pip install matplotlib==3.5.0 -q')
get_ipython().system('pip install -U scikit-learn -q')

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import seaborn as sns
import phik
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score, accuracy_score
import shap


# ***Функции:***

# In[2]:


def get_unique_values_for_each_column(data):
    '''Вывод на экран всех уникальных значений для каждого столбца с типом object для проверки неявных дублей

    Принимаемые агрументы:
        data -- DataFrame, содержащий значения для проверки неявных дублей
    '''

    # если в DataFrame есть столбцы с типом object
    if (data.dtypes == 'object').sum() > 0:
        for column in data.columns:
            # если тип значений столбца является object
            if data[column].dtype == 'object':
                print(f'Столбец \'{column}\' имеет уникальные значения:')
                display(list(data[column].unique()))
    else:
        print('Столбцы с типом \'object\' отсутствуют.')


# In[3]:


def get_and_drop_full_duplicates(data):
    '''Вывод на экран всех полных дубликатов (строк-дублей), их удаление

    Принимаемые агрументы:
        data -- DataFrame, содержащий значения для проверки полных дубликатов
    '''

    # если есть полные дубликаты, то вывод их количества на экран и последующее удаление дублей
    if data.duplicated().sum() > 0:
        print(f'Количетво строк-дубликатов = {data.duplicated().sum()} шт.')

        try:
            data = data.drop_duplicates()
            print('полные дубликаты успешно удалены.')
        except:
            print('произошла ошибка при удалении полных дубликатов!')
    else:
        print('Строк-дубликатов не обнаружено.')

    return data


# ## Загрузка данных

# ### ***market_file:***

# In[4]:


try:
    market_file = pd.read_csv('/datasets/market_file.csv', decimal='.')
except:
    market_file = pd.read_csv('market_file.csv', decimal='.')

display(market_file.head())
display(market_file.info())


# ### ***market_money:***

# In[5]:


try:
    market_money = pd.read_csv('/datasets/market_money.csv', decimal='.')
except:
    market_money = pd.read_csv('market_money.csv', decimal='.')

display(market_money.head())
display(market_money.info())


# ### ***market_time:***

# In[6]:


try:
    market_time = pd.read_csv('/datasets/market_time.csv')
except:
    market_time = pd.read_csv('market_time.csv')

display(market_time.head())
display(market_time.info())


# ### ***money:***

# In[7]:


try:
    money = pd.read_csv('/datasets/money.csv', sep=';', decimal=',')
except:
    money = pd.read_csv('money.csv', sep=';', decimal=',')

display(money.head())
display(money.info())


# ## Предобработка данных

# ### Корректировка формата названий столбцов

# In[8]:


market_file.rename(
    columns={
        'Покупательская активность': 'Покупательская_активность',
        'Тип сервиса': 'Тип_сервиса',
        'Разрешить сообщать': 'Разрешить_сообщать'
    },
    inplace=True
)

print('Названия столбцов в "market_file" после форматирования:')
market_file.columns


market_time.rename(
    columns={
        'минут': 'Минут'
    },
    inplace=True
)

print('Названия столбцов в "market_time" после форматирования:')
market_time.columns


# Оставшиеся столбцы корректные как ***market_file*** и ***market_time***, так и в других таблицах, форматирование не требуется.

# ### Корректировка типа значений столбцов

# Типы значений корректны, форматирование не требуется.

# ### Обработка пропусков

# Пропуски не обнаружены, корректировка не требуется.

# ### Проверка дубликатов

# ***Проверка неявных дублей*** (получение уникальных значений в каждом категориальном столбце через функцию *get_unique_values_for_each_column()*) и ***проверка полных дубликатов с последующим их удалением*** (получение количества полных дубликатов через функцию *get_and_drop_full_duplicates()*):

# #### ***market_file:***

# In[9]:


get_unique_values_for_each_column(market_file)


# In[10]:


market_file['Покупательская_активность'] = market_file['Покупательская_активность'].replace(
    {
    'Снизилась': 'cнизилась',
    'Прежний уровень': 'прежний уровень'
    }
)

market_file['Тип_сервиса'] = market_file['Тип_сервиса'].replace('стандартт', 'стандарт')


# In[11]:


market_file = get_and_drop_full_duplicates(market_file)


# #### ***market_money:***

# In[12]:


get_unique_values_for_each_column(market_money)


# In[13]:


market_money = get_and_drop_full_duplicates(market_money)


# #### ***market_time:***

# In[14]:


get_unique_values_for_each_column(market_time)


# In[15]:


market_time['Период'] = market_time['Период'].replace('предыдцщий_месяц', 'предыдущий_месяц')


# In[16]:


market_time = get_and_drop_full_duplicates(market_time)


# #### ***money:***

# In[17]:


get_unique_values_for_each_column(money)


# In[18]:


money = get_and_drop_full_duplicates(money)


# ## Исследовательский анализ данных

# Для каждого столбца с количественными типами значений каждой таблицы:
# * построим диаграмму размаха,
# * выведем статистическое описание,
# * построим гистограмму.
# 
# Для каждого столбца с качественными типами значений каждой таблицы:
# * построим круговую диаграмму.
# 
# Оценим каждый из столбцов и сделаем вывод.

# ### Анализ таблицы market_file

# In[19]:


market_file.head()


# #### Покупательская активность:

# In[20]:


market_file['Покупательская_активность'].value_counts().plot.pie(autopct='%1.1f%%')
plt.ylabel('')
plt.title(f"Круговая диаграмма покупательской активности клиентов")

plt.show


# #### Типы сервиса:

# In[21]:


market_file['Тип_сервиса'].value_counts().plot.pie(autopct='%1.1f%%')
plt.ylabel('')
plt.title(f"Круговая диаграмма типов сервисов для клиентов")

plt.show()


# #### Разрешение присылать покупателю доп.предложения о товаре:

# In[22]:


market_file['Разрешить_сообщать'].value_counts().plot.pie(autopct='%1.1f%%')
plt.ylabel('')
plt.title(f"Круговая диаграмма доли клиентов, \nразрешивших присылать им доп.предложения о товаре")

plt.show()


# #### Среднемесячное значение маркетинговых коммуникаций компании (рассылок, звонков, показов рекламы и т.д.) для покупателей:

# In[23]:


fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(10, 10))


# Диаграмма размаха для 'Маркет_актив_6_мес'
axes[0, 0].boxplot(market_file['Маркет_актив_6_мес'])
axes[0, 0].set_title('Диаграмма размаха для среднемесячных значений \nмаркетинговых коммуникаций \nза последние 6 месяцев')
axes[0, 0].set_ylabel('Среднемесячное значение')
axes[0, 0].set_ylim(
    min(
        market_file['Маркет_актив_6_мес'].min(), 
        market_file['Маркет_актив_тек_мес'].min()
    ), 
    max(
        market_file['Маркет_актив_6_мес'].max(), 
        market_file['Маркет_актив_тек_мес'].max()
    ))

# Диаграмма размаха для 'Маркет_актив_тек_мес'
# не требуется

# Гистограмма для 'Маркет_актив_6_мес'
axes[1, 0].hist(market_file['Маркет_актив_6_мес'])
axes[1, 0].set_title('Гистограмма значений \nмаркетинговых коммуникаций \nза последние 6 месяцев')
axes[1, 0].set_xlabel('Среднемесячное значение')
axes[1, 0].set_ylabel('Количество покупателей')

# Диаграмма для 'Маркет_актив_тек_мес'
#axes[1, 1].hist(market_file['Маркет_актив_тек_мес'])
sns.countplot(x='Маркет_актив_тек_мес', data=market_file, ax=axes[1, 1])
axes[1, 1].set_title('Диаграмма значений \nмаркетинговых коммуникаций \nза последний месяц')
axes[1, 1].set_xlabel('Значение')
axes[1, 1].set_ylabel('Количество покупателей')

# Статистическое описание данных для 'Маркет_актив_6_мес'
axes[2, 0].axis('off')
axes[2, 0].text(0.05, 0.95, market_file['Маркет_актив_6_мес'].describe().to_string(), fontsize=12, va='top', ha='left')

# Статистическое описание данных для 'Маркет_актив_тек_мес'
axes[2, 1].axis('off')
axes[2, 1].text(0.05, 0.95, market_file['Маркет_актив_тек_мес'].describe().to_string(), fontsize=12, va='top', ha='left')


plt.tight_layout()
plt.show()


# #### Длительность сроков с момента регистрации:

# In[24]:


# Диаграмма размаха для 'Длительность'
plt.boxplot(market_file['Длительность'])
plt.title('Диаграмма размаха для количества дней \nс момента регистрации разных клиентов')
plt.ylabel('Количество дней')

plt.show()


# Гистограмма для 'Длительность'
plt.hist(market_file['Длительность'], bins=25)
plt.title('Гистограмма количества дней с момента регистрации')
plt.xlabel('Количество дней')
plt.ylabel('Количество покупателей')

plt.show()


# Статистическое описание данных для 'Длительность'
market_file['Длительность'].describe()


# #### Среднемесячная доля покупок по акции от общего числа покупок клиента:

# In[25]:


# Диаграмма размаха для 'Акционные_покупки'
plt.boxplot(market_file['Акционные_покупки'])
plt.title('Диаграмма размаха для среднемесячных долей покупок по акции')
plt.ylabel('Срднемесячные доли покупок по акции')

plt.show()


# Гистограмма для 'Акционные_покупки'
plt.hist(market_file['Акционные_покупки'], bins=25)
plt.title('Гистограмма среднемесячной доли покупок по акции')
plt.xlabel('Доля покупок по акции')
plt.ylabel('Количество покупателей')

plt.show()


# Статистическое описание данных для 'Акционные_покупки'
market_file['Акционные_покупки'].describe()


# #### Топ категории товаров за последние 6 месяцев:

# In[26]:


market_file['Популярная_категория'].value_counts().plot.pie(autopct='%1.1f%%')
plt.ylabel('')
plt.title(f"Круговая диаграмма популярных продуктов")

plt.show()


# #### Среднее количество просмотренных категорий за визит:

# In[27]:


plt.figure(figsize=(15, 7))
sns.countplot(x='Средний_просмотр_категорий_за_визит', data=market_file)
plt.title('Диаграмма среднего количества просмотренных категорий за визит')
plt.xlabel('Среднее количество категорий')
plt.ylabel('Количество покупателей')

plt.show()


# Статистическое описание данных для 'Средний_просмотр_категорий_за_визит'
market_file['Средний_просмотр_категорий_за_визит'].describe()


# #### Количество неоплаченных продуктов за квартал:

# In[28]:


plt.figure(figsize=(15, 7))
sns.countplot(x='Неоплаченные_продукты_штук_квартал', data=market_file)
plt.title('Диаграмма количества неоплаченных продуктов за квартал')
plt.xlabel('Количество продуктов')
plt.ylabel('Количество покупателей')

plt.show()


# Статистическое описание данных для 'Неоплаченные_продукты_штук_квартал'
market_file['Неоплаченные_продукты_штук_квартал'].describe()


# #### Ошибки сервиса:

# In[29]:


plt.figure(figsize=(15, 7))
sns.countplot(x='Ошибка_сервиса', data=market_file)
plt.title('Диаграмма количества сбоев за последние 3 месяца')
plt.xlabel('Число сбоев')
plt.ylabel('Количество покупателей')

plt.show()


# Статистическое описание данных для 'Ошибка_сервиса'
market_file['Ошибка_сервиса'].describe()


# #### Среднее количество страниц, просмотренных за визит:

# In[30]:


plt.figure(figsize=(15, 7))
sns.countplot(x='Страниц_за_визит', data=market_file)
plt.title('Диаграмма среднего количества страниц, \nпросмотренных за один везит \nза последние 3 месяца')
plt.xlabel('Среднее количество страниц')
plt.ylabel('Количество покупателей')

plt.show()


# Статистическое описание данных для 'Страниц_за_визит'
market_file['Страниц_за_визит'].describe()


# #### Выводы об исследовательском анализе market_file

# ***Выводы по столбцам:***
# 
# * на текущий момент покупательская активность снизилась у 38.3% покупателей, у оставшихся покупателей активность сохраняется (61.7%)
# * большинство покупателей имеют тип сервиса "стандарт" (71.1%), остальные - "премиум" (28.9%)
# * большинство покупателей дали согласие на рассылку им информации о доп.продуктах (74%), остальные отказались (26%)
# * за последние 6 месяцев в среднем на одного покупателя приходилось около 4 маркетинговых активностей (звонков, рассылок и т.д.) - почти 400 покупателей имеют такой показатель, для остальных покупателей оценки распределены от 0.9 до 6.6
# * в последний месяц большинство покупателей также получили внимание в рамках 4 маркетинговых активностей, но число покупателей с данной оценкой возросло до 700, для остальных покупателей оценки распределены от 3 до 5
# * среднее количество дней после регистрации пользователей - около 600 дней, сроки с момента регистрации варьируются от 110 до 1079 дней
# * в среднем большинство покупателей имеют в своей корзине от 17% до 30% продуктов с действующей акцией
# * "Товары для детей" являются самой популярной категорией товаров (25.4%)
# * в среднем за последний месяц клиенты просматривают за один визит от 2 до 4 категорий товаров
# * большинство покупателей имеют в своей корзине от 1 до 4 неоплаченных товаров
# * за последний месяц у покупателей имеется 4 сбоя при посещении сайта, для большинства покупателей произошло от 3 до 6 сбоев
# * в среднем за один визит покупатели посещают 8 страниц с товарами
# 
# ***Общие статистические выводы:***
# 
# * обнаружены выбросы, но оснований считать их аномалиями нет
# * большинство количественных показателей имеют нормальное распределение или приближенное к нему (Маркет_актив_6_мес', 'Маркет_актив_тек_мес', 'Длительность', 'Средний_просмотр_категорий_за_визит', 'Ошибка_сервиса'), у остальных столбцов с количественным типом оно отсутствует, но не является критичным показателем

# ### Анализ таблицы market_money

# In[31]:


market_money.head()


# #### Выручка:

# In[32]:


# Диаграмма размаха для 'Выручка'
plt.boxplot(market_money['Выручка'])
plt.title('Диаграмма размаха для выручки каждого покупателя за весь период')
plt.ylabel('Выручка, у.е.')

plt.show()


# Гистограмма для 'Выручка'
plt.hist(market_money['Выручка'], bins=25)
plt.title('Гистограмма выручки каждого покупателя за весь период')
plt.xlabel('Выручка, у.е.')
plt.ylabel('Количество покупателей')

plt.show()


# Статистическое описание данных для 'Выручка'
market_money['Выручка'].describe()


# Обнаружена аномально высокое значение выручки по одному из покупателей. Получим список покупателей с аномальной выручкой свыше 20 000 у.е.:

# In[33]:


ids_to_delete = market_money.loc[market_money['Выручка'] > 20000]['id']

market_money[market_money['id'].isin(ids_to_delete)]


# In[34]:


# удаление пользователя из всех таблиц
market_file = market_file[~market_file['id'].isin(ids_to_delete)]

market_money = market_money[~market_money['id'].isin(ids_to_delete)]

market_time = market_time[~market_time['id'].isin(ids_to_delete)]

money = money[~money['id'].isin(ids_to_delete)]


# In[35]:


# Статистическое описание данных для 'Выручка'
market_money['Выручка'].describe()


# Добавим числовое обозначение для периода:

# In[36]:


market_money['Период_код'] = market_money['Период'].map(
    {
        'препредыдущий_месяц': 1,
        'предыдущий_месяц': 2,
        'текущий_месяц': 3
    }
)

market_money = market_money.sort_values(by='Период_код')

market_money.head()


# In[37]:


# Гистограмма для 'Выручка' по периодам
plt.bar(
    market_money.groupby('Период_код').sum().index, 
    market_money.groupby('Период_код').sum()['Выручка'],
    width=0.5
)
plt.title('Выручка по периодам')
plt.xlabel('Период')
plt.ylabel('Выручка, у.е.')
plt.grid()

plt.gca().yaxis.set_major_formatter(ScalarFormatter())
plt.ticklabel_format(style='plain', axis='y', scilimits=(0, 0))
plt.xticks([1, 2, 3], ['препредыдущий_месяц', 'предыдущий_месяц', 'текущий_месяц'])

plt.show()


market_money.groupby('Период').sum().sort_values(by='Период_код').drop(['id', 'Период_код'], axis=1)


# #### Выводы об исследовательском анализе market_money

# ***Выводы:***
# 
# * обнаружен выброс по объему выручки за весь период - 106 862.2 у.е., аномалия удалена из всех таблиц
# * большинство покупателей в среднем тратят в месяц от 4 591 до 5 363 у.е., в среднем в месяц выручка составляет 5 029 у.е. по одному покупателю
# * с каждым месяцем выручка по покупателям росла, в предыдущем месяце она выросла почти на 146 тыс. у.е., в текущем месяце - почти на 492 тыс. у.е.

# ### Анализ таблицы market_time

# In[38]:


market_time.head()


# #### Время на сайте:

# In[39]:


plt.figure(figsize=(15, 7))
sns.countplot(x='Минут', data=market_time)
plt.title('Диаграмма времени проведенного на сайте')
plt.xlabel('Минуты')
plt.ylabel('Количество покупателей')

plt.show()


# In[40]:


# Гистограмма для 'Минут' по периодам
plt.bar(
    market_time.groupby('Период').sum().index, 
    market_time.groupby('Период').sum()['Минут'],
    width=0.5
)
plt.title('Минуты по периодам')
plt.xlabel('Период')
plt.ylabel('Минуты')
plt.grid()

plt.gca().yaxis.set_major_formatter(ScalarFormatter())
plt.ticklabel_format(style='plain', axis='y', scilimits=(0, 0))

plt.show()


market_time.groupby('Период').sum().drop('id', axis=1)


# #### Выводы об исследовательском анализе market_time

# ***Выводы:***
# 
# * большинство покупателей были на сайте за весь период от 10 до 16 минут, в среднем на сайте проведено 13 минут одним покупателем за весь период
# * общее время посещения сайта всеми покупателями немного снизилось в целом, но осталось примерно на том же уровне - 17 тыс. минут

# ### Анализ таблицы money

# In[41]:


money.head()


# #### Прибыль:

# In[42]:


# Диаграмма размаха для 'Прибыль'
plt.boxplot(money['Прибыль'])
plt.title('Диаграмма прибыли от покупателя')
plt.ylabel('Прибыль, у.е.')

plt.show()


# Гистограмма для 'Прибыль'
plt.hist(money['Прибыль'], bins=25)
plt.title('Гистограмма прибыли от покупателя')
plt.xlabel('Прибыль, у.е.')
plt.ylabel('Количество покупателей')

plt.show()


# Статистическое описание данных для 'Прибыль'
money['Прибыль'].describe()


# #### Выводы об исследовательском анализе money

# ***Выводы:***
# 
# * большинство покупателей приносят прибыль от 3.3 до 4.67 у.е. для магазина, в среднем один пользователь приносит 4 у.е. прибыли

# ### Отбор клиентов с покупательской активностью не менее трёх месяцев

# Сформируем сводную таблицу, преобразовав периоды в столбцы, чтобы в строке содержалась информация о выручке одного покупателя в разные периоды.

# In[43]:


pivot_market_money = market_money.pivot_table(
    index='id',
    columns='Период',
    values='Выручка'
).reset_index()

pivot_market_money.rename(
    columns={
        'предыдущий_месяц': 'Выручка_предыдущий_месяц',
        'препредыдущий_месяц': 'Выручка_препредыдущий_месяц',
        'текущий_месяц': 'Выручка_текущий_месяц'
    },
    inplace=True
)

pivot_market_money = pivot_market_money[[
    'id',
    'Выручка_препредыдущий_месяц',
    'Выручка_предыдущий_месяц',
    'Выручка_текущий_месяц'
]]

pivot_market_money.head()


# Оставим в таблице только тех покупателей, у которых была выручка в каждом из представленных периодов.

# In[44]:


pivot_market_money = pivot_market_money.loc[
    (pivot_market_money['Выручка_препредыдущий_месяц'] > 0) & (pivot_market_money['Выручка_предыдущий_месяц'] > 0) & (pivot_market_money['Выручка_текущий_месяц'] > 0)
]

pivot_market_money.head()


# В полученной таблице ***pivot_market_money*** информация по покупателем, по которым была выручка каждый месяц за последние 3 месяца.

# ## Объединение таблиц

# Создадим сводную таблицу на основании ***market_time***, где для каждого месяца будет отдельный столбец с временем, проведенном на сайте каждым покупателем.

# In[45]:


pivot_market_time = market_time.pivot_table(
    index='id',
    columns='Период',
    values='Минут'
).reset_index()

pivot_market_time.rename(
    columns={
        'предыдущий_месяц': 'Минуты_предыдущий_месяц',
        'текущий_месяц': 'Минуты_текущий_месяц'
    },
    inplace=True
)

pivot_market_time = pivot_market_time[[
    'id',
    'Минуты_предыдущий_месяц',
    'Минуты_текущий_месяц'
]]

pivot_market_time.head()


# Объединим таблицы ***market_file***, ***pivot_market_money***, ***pivot_market_time*** по покупателям, приносящим постоянную ежемесячную выручку за последние 3 месяца.

# In[46]:


general_market_table = market_file.merge(pivot_market_money, on='id', how='right')
general_market_table = general_market_table.merge(pivot_market_time, on='id', how='left')

general_market_table.head()


# In[47]:


general_market_table.loc[
    (general_market_table['Покупательская_активность'].isna()) |
    (general_market_table['Тип_сервиса'].isna()) |
    (general_market_table['Разрешить_сообщать'].isna()) |
    (general_market_table['Маркет_актив_6_мес'].isna()) |
    (general_market_table['Маркет_актив_тек_мес'].isna()) |
    (general_market_table['Длительность'].isna()) |
    (general_market_table['Акционные_покупки'].isna()) |
    (general_market_table['Популярная_категория'].isna()) |
    (general_market_table['Средний_просмотр_категорий_за_визит'].isna()) |
    (general_market_table['Неоплаченные_продукты_штук_квартал'].isna()) |
    (general_market_table['Ошибка_сервиса'].isna()) |
    (general_market_table['Страниц_за_визит'].isna()) |
    (general_market_table['Выручка_препредыдущий_месяц'].isna()) |
    (general_market_table['Выручка_предыдущий_месяц'].isna()) |
    (general_market_table['Выручка_текущий_месяц'].isna()) |
    (general_market_table['Минуты_предыдущий_месяц'].isna()) |
    (general_market_table['Минуты_текущий_месяц'].isna())
]


# ## Корреляционный анализ

# Т.к. не все признаки распределены нормально, для оценки коррекляции используем Phik. Построим матрицу корреляции.

# In[48]:


phik_correlation_matrix_market_file = general_market_table.drop('id', axis=1).phik_matrix(
    interval_cols=[
        'Маркет_актив_6_мес',
        'Длительность',
        'Акционные_покупки',
        'Выручка_препредыдущий_месяц',
        'Выручка_предыдущий_месяц',
        'Выручка_текущий_месяц'
    ]
)


# In[49]:


# Визуализация матрицы корреляции
plt.figure(figsize=(12, 10))
sns.heatmap(phik_correlation_matrix_market_file, annot=True, cmap='coolwarm', vmin=0, vmax=1)
plt.title('Матрица корреляции Phik')
plt.show()


# **Мультиколлинеарность** между входящими признаками не обнаружена.
# 
# 
# **Наивысшая зависимость** (свыше 0.9) между прогнозируемым признаком "Покупательская_способность" и данными отсутствует.
# 
# 
# **Высокая положительная зависимость** (0.7-0.9) выявлена между прогнозируемым признаком "Покупательская_способность" и "Страниц_за_визит".
# 
# 
# **Умеренная положительная зависимость** (0.5-0.7) выявлена между прогнозируемым признаком "Покупательская_способность" и признаками: 
# 
# * "Маркет_актив\_6\_мес"
# * "Акционные_покупки"
# * "Средний_просмотр_категорий_за_визит"
# * "Выручка_препредыдущий_месяц"
# * "Минуты_предыдущий_месяц"
# * "Минуты_текущий_месяц"

# ## Обучение и отбор лучшей модели с использованием пайплайнов

# In[50]:


general_market_table.head()


# Разобьем имеющиеся данные на тренировочную и тестовую выборку. В качестве входящих признаков не будем использовать:
# 
# * "id" - технический столбец
# * "Покупательская_активность" - является целевым признаком
# * "Выручка_текущий_месяц" - логически взаимосвязана с целевым признаком
# * "Минуты_текущий_месяц" - логически взаимосвязана с целевым признаком

# In[51]:


RANDOM_STATE = 42
TEST_SIZE = 0.25

X_train, X_test, y_train, y_test = train_test_split(
    general_market_table.drop(['id','Покупательская_активность', 'Выручка_текущий_месяц', 'Минуты_текущий_месяц'], axis=1),
    general_market_table['Покупательская_активность'],
    test_size = TEST_SIZE, 
    random_state = RANDOM_STATE,
    stratify = general_market_table['Покупательская_активность'])


print('X_train:')
display(X_train.head())

print('X_test:')
display(X_test.head())

# Запишем список исходных столбцов до преобразования
X_columns = X_train.columns


# Закодируем целевые признаки для корректной работы модели в дальнейшем и возврате не string, а int.

# In[52]:


label_encoder = LabelEncoder()

print('y_train (до преобразования):')
display(y_train[:5])

print('y_test (до преобразования):')
display(y_test[:5])

y_train = label_encoder.fit_transform(y_train)
y_test = label_encoder.transform(y_test)


print('y_train:')
display(y_train[:5])

print('y_test:')
display(y_test[:5])


# Сформируем списки входящих признаков, их столбцы:
# 
# * с категориальными признаками
# * с упорядоченных категориальными признаками
# * с количественными признаками

# In[53]:


ohe_columns = ['Популярная_категория']

ord_columns = ['Тип_сервиса', 'Разрешить_сообщать']

num_columns = ['Маркет_актив_6_мес', 'Маркет_актив_тек_мес', 'Длительность',
               'Акционные_покупки', 'Средний_просмотр_категорий_за_визит', 'Неоплаченные_продукты_штук_квартал', 
               'Ошибка_сервиса', 'Страниц_за_визит', 'Выручка_препредыдущий_месяц',
              'Выручка_предыдущий_месяц', 'Минуты_предыдущий_месяц']


# Создадим пайплайны для подготовки категориальных данных.

# In[54]:


ohe_pipe = Pipeline(
    [
        (
            'simpleImputer_ohe', 
            SimpleImputer(missing_values=np.nan, strategy='most_frequent')
        ),
        (
            'ohe', 
            OneHotEncoder(drop='first', handle_unknown='ignore')
        )
    ]
)


# In[55]:


ord_pipe = Pipeline(
    [
        (
            'simpleImputer_before_ord', 
            SimpleImputer(missing_values=np.nan, strategy='most_frequent')
        ),
        (
            'ord',
            OrdinalEncoder(
                categories=[
                    ['премиум', 'стандарт'],
                    ['да', 'нет']
                ], 
                handle_unknown='use_encoded_value',
                unknown_value=np.nan
            )
        ),
        (
            'simpleImputer_after_ord', 
            SimpleImputer(missing_values=np.nan, strategy='most_frequent')
        )
    ]
)


# Общий пайплайн для подготовки данных:

# In[56]:


data_preprocessor = ColumnTransformer(
    [
        ('ohe', ohe_pipe, ohe_columns),
        ('ord', ord_pipe, ord_columns),
        ('num', MinMaxScaler(), num_columns)
    ], 
    remainder='passthrough'
)


# Итоговый пайплайн:

# In[57]:


pipe_final= Pipeline(
    [
        ('preprocessor', data_preprocessor),
        ('models', DecisionTreeClassifier(random_state=RANDOM_STATE))
    ]
)


# Сформируем словарь гиперпараметров:

# In[58]:


param_grid = {
    'preprocessor__num': [
        StandardScaler(), 
        MinMaxScaler(), 
        RobustScaler(), 
        'passthrough'
    ],
    'models' : [
        KNeighborsClassifier(),
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        LogisticRegression(
            random_state=RANDOM_STATE, 
            solver='liblinear', 
            penalty='l1'
        ),
        SVC(random_state=RANDOM_STATE, probability=True)
    ]
}


# Определим лучшую модель. Для этого используем метрику "ROC AUC". 
# 
# "ROC AUC" наиболее подходящая для оценки, т.к. прогнозируемый признак имеет бинарность. Также классы не сбалансированы. "ROC AUC" учитывает соотношение чувствительности и специфичности модели на разных порогах.

# In[59]:


grid = GridSearchCV(
    pipe_final, 
    param_grid=param_grid, 
    cv=5, 
    scoring='roc_auc',
    n_jobs=-1
)

grid.fit(X_train, y_train)


# In[60]:


best_pipline = grid.best_estimator_

print('Лучшая модель и её параметры:\n\n', best_pipline)
print("ROC AUC Score лучшей модели:", grid.best_score_)


# In[61]:


y_pred_proba = best_pipline.predict_proba(X_test)

roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])

print("ROC AUC на тестовом наборе:", roc_auc)


# ## Анализ важности признаков

# In[62]:


processed_X_train = best_pipline.named_steps['preprocessor'].transform(X_train)
processed_X_test = best_pipline.named_steps['preprocessor'].transform(X_test)


# In[63]:


feature_names = best_pipline.named_steps['preprocessor'].get_feature_names_out(input_features=X_train.columns)

# Создаём explainer и вычисляем значения SHAP
background_data = shap.sample(processed_X_train, 10)
explainer = shap.KernelExplainer(best_pipline.named_steps['models'].predict, background_data)
shap_values = explainer.shap_values(processed_X_test)

# Преобразуем shap_values в объект Explanation
explanation = shap.Explanation(shap_values, feature_names=feature_names)


# In[64]:


plt.title('Диаграмма SHAP для оценки важности признаков')
plt.ylabel("Входящие данные")

shap.plots.bar(explanation)


# Наибольшее влияние на прогноз оказывают:
# * минуты, проведенные покупателем на сайте в прошлом месяце
# * страницы, посещенные за один визит
# * акционные покупки

# ## Сегментация покупателей

# Спрогнозируем понижение спроса у покупателей в будущем месяце:

# In[65]:


general_pred_proba = best_pipline.predict_proba(general_market_table[X_columns])[:, 1]

#general_market_table['Прогноз_активность'] = np.where(general_pred == 0, 'Снизится', 'Останется прежней')
general_market_table['Вероятность_снижения_активности'] = general_pred_proba

columns = general_market_table.columns.tolist()

# Перемещаем последний столбец на второе место
columns.insert(1, columns.pop(-1))

# Переупорядочиваем столбцы в DataFrame
general_market_table = general_market_table[columns]

general_market_table.head()


# Добавим в общую таблицу ***general_market_table*** данные о прибыльности из таблицы ***money***.

# In[66]:


general_market_table = general_market_table.merge(money, on='id', how='left')

general_market_table.head()


# Построим диаграмму рассеяния для визуального отбора уровня прибыли и вероятности снижения активности, при которых мы будем анализировать покупателей и предлагать стратегию для компании.

# In[67]:


sns.scatterplot(x='Прибыль', y='Вероятность_снижения_активности', data=general_market_table)

plt.title('Диаграмма рассеяния между прибылью и вероятностью снижения активности')
plt.xlabel('Прибыль')
plt.ylabel('Вероятность снижения активности')

plt.show()


# Отберем покупателей с прибылью выше 2.7 и вероятностью снижения активности выше 0.8 - таким образом, мы проанализируем большой пласт покупателей, которые могут принести неплохую прибыль, но есть высокий риск ее упустить из-за снижения их активнонсти.

# In[68]:


general_market_table_for_segmentation = general_market_table.loc[
    (general_market_table['Вероятность_снижения_активности'] > 0.8) & (general_market_table['Прибыль'] > 2.7)
]

display(general_market_table_for_segmentation.info())

general_market_table_for_segmentation.head()


# Оценим объем прибыли по каждой категории популярных товаров среди покупателей на гистограмме:

# In[69]:


profit_by_category = general_market_table_for_segmentation.groupby('Популярная_категория')['Прибыль'].sum().sort_values()

plt.barh(profit_by_category.index, profit_by_category.values)
plt.title('Прибыль по популярным категориям')
plt.xlabel('Объём прибыли')
plt.ylabel('Популярная категория')

plt.show()


profit_by_category = general_market_table_for_segmentation.groupby('Популярная_категория').size().sort_values()

plt.barh(profit_by_category.index, profit_by_category.values)
plt.title('Количество покупателей по популярным категориям')
plt.xlabel('Количество покупателей')
plt.ylabel('Популярная категория')

plt.show()


# Топ категорий товаров, прибыль от продажи которых составляет основную долю (свыше 575 у.е. прибыли в категории):
# 
# * Товары для детей
# * Домашний текстиль
# * Мелкая бытовая техника и электроника
# 
# Отберем покупателей с данными категориями товаров:

# In[70]:


top_categories = ['Товары для детей', 'Домашний текстиль', 'Мелкая бытовая техника и электроника']


# In[71]:


customer_with_top_categories = general_market_table_for_segmentation.loc[
    general_market_table_for_segmentation['Популярная_категория'].isin(top_categories)
]

print(
    'Прибыль отобранных покупателей составляет',
    round(customer_with_top_categories['Прибыль'].sum(), 2),
    'у.е. от общей прибыли(',
    round((customer_with_top_categories['Прибыль'].sum() / general_market_table_for_segmentation['Прибыль'].sum() * 100), 2),
    '%)'
)


print('\nИз них:')

print(
    'Прибыль покупателей с категорией "Товары для детей" составляет',
    round(customer_with_top_categories.loc[customer_with_top_categories['Популярная_категория'] == 'Товары для детей']['Прибыль'].sum(), 2),
    'у.е. от общей прибыли(',
    round((customer_with_top_categories.loc[customer_with_top_categories['Популярная_категория'] == 'Товары для детей']['Прибыль'].sum() / general_market_table_for_segmentation['Прибыль'].sum() * 100), 2),
    '%)'
)

print(
    'Прибыль покупателей с категорией "Домашний текстиль" составляет',
    round(customer_with_top_categories.loc[customer_with_top_categories['Популярная_категория'] == 'Домашний текстиль']['Прибыль'].sum(), 2),
    'у.е. от общей прибыли(',
    round((customer_with_top_categories.loc[customer_with_top_categories['Популярная_категория'] == 'Домашний текстиль']['Прибыль'].sum() / general_market_table_for_segmentation['Прибыль'].sum() * 100), 2),
    '%)'
)

print(
    'Прибыль покупателей с категорией "Малая бытовая техника и электроника" составляет',
    round(customer_with_top_categories.loc[customer_with_top_categories['Популярная_категория'] == 'Мелкая бытовая техника и электроника']['Прибыль'].sum(), 2),
    'у.е. от общей прибыли(',
    round((customer_with_top_categories.loc[customer_with_top_categories['Популярная_категория'] == 'Мелкая бытовая техника и электроника']['Прибыль'].sum() / general_market_table_for_segmentation['Прибыль'].sum() * 100), 2),
    '%)'
)


# Проанализируем отобранных покупателей по прибыли в зависимости от типа сервиса:

# In[72]:


profit_by_type_service = general_market_table_for_segmentation.groupby('Тип_сервиса')['Прибыль'].sum().sort_values()

customer_with_top_categories['Тип_сервиса'].value_counts().plot.pie(autopct='%1.1f%%')
plt.ylabel('')
plt.title(f"Круговая диаграмма типов сервиса для отобранных покупателей")

plt.show()


plt.bar(profit_by_type_service.index, profit_by_type_service.values)
plt.title('Прибыль по типам сервиса')
plt.xlabel('Тип сервиса')
plt.ylabel('Объём прибыли')

plt.show()


# Проанализируем отобранных покупателей по акционным покупкам среди всех покупателей:

# In[73]:


general_market_table_for_segmentation['Топ_категории'] = general_market_table_for_segmentation['Популярная_категория'].apply(lambda x: x if x in top_categories else 'Прочие')

general_market_table_for_segmentation.groupby('Топ_категории').sum()['Акционные_покупки'].plot.pie(autopct='%1.1f%%')
plt.ylabel('')
plt.title("Круговая диаграмма акционных покупок для отобранных покупателей и прочих категорий")

plt.show()


# ***Выводы по покупателем в зоне риска снижения активности:***
# 
# * основную долю прибыли приносят категории: 
# 
#     * Товары для детей
#     * Домашний текстиль
#     * Мелкая бытовая техника и электроника
#     
# * 73% покупателей с высокой прибылью и с риском снижения активности имеют статус "стандарт"
# * 62% акционных товаров скупают покупатели с высокой прибылью и с риском снижения активности
# 
# ***Предложения:***
# 
# * сосредоточиться на повышении лояльности и на привлечении покупателей со статусом "стандарт"
# * запускать акции по наиболее прибыльным категориям товаров для увеличения объемов потребления и прибыли

# ## Общий вывод

# **В рамках проекта было выполнено:** 
# 
# **1. Загрузка данных о покупателях из:** 
# 
# * market_file.csv - данные о поведении покупателя на сайте, о коммуникациях с покупателем и его продуктовом поведении;
# * market_money.csv - данныме о выручке, которую получает магазин с покупателя, то есть сколько покупатель всего потратил за период взаимодействия с сайтом;
# * market_time.csv - данные о времени (в минутах), которое покупатель провёл на сайте в течение периода;
# * money.csv - данныме о среднемесячной прибыли продавца за последние 3 месяца: какую прибыль получает магазин от продаж каждому покупателю.
# 
# 
# 
# **2. Предобработка данных:** 
# 
# * корректировка формата названий столбцов;
# * проверка типов значений;
# * проверка пропусков;
# * проверка и корректировка неявных дубликатов;
# * устранение полных дубликатов.
# 
# 
# 
# **3.  Исследовательский анализ данных:** 
# 
# * анализ был произведен по всем данным каждой таблицы:
#     * соотношение покупательской активности среди покупателей;
#     * соотношение типов сервисов среди покупателей;
#     * соотношение согласия на получение маркетинговых рассылок и звонков среди покупателей;
#     * средние объемы маркетинговых активностей для покупателей;
#     * длительность с момента регистрации среди покупателей;
#     * объем покупок акционных товаров;
#     * популярные категории товаров;
#     * среднее количество просматриваемых категорий за один визит;
#     * объем неоплаченных товаров, находящихся в корзине покупателей;
#     * объем ошибок при посещении сайта;
#     * среднее количество страниц, просматриваемых за визит;
#     * объем выручки от покупателей по периодам;
#     * среднее время, которое покупатели проводят на сайте;
#     * объем прибыли от покупателей.
# * отбор покупателей с постоянной выручкой на протяжении послежних 3-х месяцев.
# 
# 
# 
# **4. Объединение таблиц:** 
# 
# * объединение таблиц market_file, market_money, market_time;
# * выделением отдельных столбцов для разных периодов под выручку и время, проводимое на сайте.
# 
# 
# 
# **5. Корреляционный анализ:** 
# 
# * мультиколлинеарность между входящими признаками не обнаружена;
# * наивысшая зависимость** (свыше 0.9) между прогнозируемым признаком "Покупательская_способность" и данными отсутствует;
# * высокая положительная зависимость (0.7-0.9) выявлена между прогнозируемым признаком "Покупательская_способность" и "Страниц_за_визит";
# * умеренная положительная зависимость (0.5-0.7) выявлена между прогнозируемым признаком "Покупательская_способность" и признаками:
#     * "Маркет_актив\_6\_мес";
#     * "Акционные_покупки";
#     * "Средний_просмотр_категорий_за_визит";
#     * "Неоплаченные_продукты_штук_квартал";
#     * "Выручка_препредыдущий_месяц";
#     * "Минуты_предыдущий_месяц";
#     * "Минуты_текущий_месяц".
# 
# 
# 
# **6. Обучение и отбор лучшей модели с использованием пайплайнов:**
# 
# * сформированы пайплайны для предобработки данных и обучении моделей;
# * осуществлен перебор возможных сочетаний и гиперпараметров для автоматического получения лучшей модели;
# * отбор производился среди потенциально возможных моделей: KNeighborsClassifier(), DecisionTreeClassifier(), LogisticRegression() и  SVC();
# * получена лучшая модель - SVC;
# * оценка и выбор лучшей модели производились по метрике ROC AUC - 0.9 для полученной лучшей модели.
# 
# 
# 
# **7. Анализ важности признаков:**
# 
# * Наибольшее влияние на прогноз оказывают:
#     * минуты, проведенные покупателем на сайте в прошлом месяце
#     * страницы, посещенные за один визит
#     * акционные покупки
# 
# 
# 
# **8. Сегментация покупателей:**
# 
# * проанализирован объем прибыли по каждой категории, определены топ-категории для анализа:
#     * Товары для детей;
#     * Домашний текстиль;
#     * Мелкая бытовая техника и электроника.
# * определены доли покупателей с разными типами сервисов (73% - стандарт, 27% - премиум);
# * оценена потребляемость акционных товаров в рамках топ-категорий (62% акционных товаров были приобретены покупателями, предпочитающими топ-категории);
# * сформулированы предложения по увеличению прибыли:
#     * сосредоточиться на повышении лояльности и на привлечении покупателей со статусом "стандарт";
#     * запускать акции по наиболее прибыльным категориям товаров для увеличения объемов потребления и прибыли.
