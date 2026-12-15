{#- Great-circle distance in kilometres between two lat/lng points (in degrees). -#}
{% macro haversine_km(lat1, lng1, lat2, lng2) -%}
    round(
        2
        * 6371
        * asin(
            sqrt(
                pow(sin(radians({{ lat2 }} - {{ lat1 }}) / 2), 2)
                + cos(radians({{ lat1 }}))
                * cos(radians({{ lat2 }}))
                * pow(sin(radians({{ lng2 }} - {{ lng1 }}) / 2), 2)
            )
        ),
        3
    )
{%- endmacro %}
