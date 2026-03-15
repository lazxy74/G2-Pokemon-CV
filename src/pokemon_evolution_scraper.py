import pandas as pd
import requests
from bs4 import BeautifulSoup
import time


def normalize_name(name):
    ## 将原csv的pokemon-name转化为网站的格式
    if not name:
        return ""
    name = name.lower().replace('.', '').replace("'", '').replace(':', '')
    name = name.replace('♀', '-f').replace('♂', '-m')
    name = name.replace(' ', '-').replace('(', '').replace(')', '')

    ## 特殊处理
    form_replacements = {
        '-altered': '', '-incarnate': '', '-land': '', '-midday': '',
        '-solo': '', '-standard': '', '-plant': '', '-average': '',
        '-red-striped': '', '-male': '', '-confined': '', '-50': '',
        '-meteor': '', '-baile': '', '-ordinary': '', '-aria': '',
        '-normal': '', '-blade': ''
    }

    for old, new in form_replacements.items():
        name = name.replace(old, new)

    if name.startswith('mega-'):
        name = name.replace('mega-', '')
    if name.startswith('primal-'):
        name = name.replace('primal-', '')
    return name.rstrip('-')


def scrape_all_pokemon_stats():
    ## 一次性爬取所有的数据
    url = "https://pokemondb.net/pokedex/all"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

    try:
        print("loading...")
        time.sleep(1)

        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.find('table', {'id': 'pokedex'})

        if not table:
            print("cant find the plot")
            return {}

        pokemon_stats = {}
        rows = table.find_all('tr')[1:]

        for row in rows:
            cells = row.find_all('td')
            if len(cells) < 10:
                continue

            ## 获取网站显示的名称并标准化
            display_name = cells[1].find('a').text.strip()
            normalized_name = normalize_name(display_name)

            hp = int(cells[4].text.strip())
            attack = int(cells[5].text.strip())
            speed = int(cells[7].text.strip())

            ## 只保存每个标准名称第一次出现的数据
            if normalized_name not in pokemon_stats:
                pokemon_stats[normalized_name] = {
                    'hp': hp, 'attack': attack, 'speed': speed
                }

        print(f"total： {len(pokemon_stats)}")
        return pokemon_stats

    except Exception as e:
        print(f"fail: {e}")
        return {}


def main():
    df = pd.read_csv('../Pokemon Data/pokemon.csv')
    df[['HP', 'Attack', 'Speed']] = None
    stats_dict = scrape_all_pokemon_stats()

    ## 因为爬取的是批量数据，所以要一一对应
    matched = 0
    for idx, row in df.iterrows():
        name = normalize_name(row['Name'])
        if name in stats_dict:
            stats = stats_dict[name]
            df.at[idx, 'HP'] = stats['hp']
            df.at[idx, 'Attack'] = stats['attack']
            df.at[idx, 'Speed'] = stats['speed']
            matched += 1

    df.to_csv('pokemon_stats_final.csv', index=False)
    print(f"\ndone！成功匹配：{matched}/{len(df)} ")


if __name__ == "__main__":
    main()
