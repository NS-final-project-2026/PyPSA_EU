"""Общий набор стран и кадр для всех карт проекта."""

COMMON_COUNTRIES = (
    "AT BE BG CZ DE DK EE ES FI FR GR HR HU "
    "IE IT LT LU LV NL PL PT RO SE SI SK"
).split()

# xmin, xmax, ymin, ymax; EPSG:3035, метры.
MAP_EXTENT = (2.6e6, 6.0e6, 1.35e6, 5.35e6)

# Названия стран в таблице электростанций -> двухбуквенные коды.
COUNTRY_CODES = {'Austria': 'AT',
 'Belgium': 'BE',
 'Bulgaria': 'BG',
 'Croatia': 'HR',
 'Cyprus': 'CY',
 'Czechia': 'CZ',
 'Denmark': 'DK',
 'Estonia': 'EE',
 'Finland': 'FI',
 'France': 'FR',
 'Germany': 'DE',
 'Greece': 'GR',
 'Hungary': 'HU',
 'Ireland': 'IE',
 'Italy': 'IT',
 'Latvia': 'LV',
 'Lithuania': 'LT',
 'Luxembourg': 'LU',
 'Malta': 'MT',
 'Netherlands': 'NL',
 'Poland': 'PL',
 'Portugal': 'PT',
 'Romania': 'RO',
 'Slovakia': 'SK',
 'Slovenia': 'SI',
 'Spain': 'ES',
 'Sweden': 'SE',
 'Albania': 'AL',
 'Bosnia and Herzegovina': 'BA',
 'Kosovo': 'XK',
 'Moldova': 'MD',
 'Montenegro': 'ME',
 'North Macedonia': 'MK',
 'Norway': 'NO',
 'Serbia': 'RS',
 'Switzerland': 'CH',
 'Ukraine': 'UA',
 'United Kingdom': 'GB'}
