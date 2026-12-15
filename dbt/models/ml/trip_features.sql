{{ config(alias="trip_features") }}

-- One row per completed ride: model features plus the label (trip_duration_mins).
-- Read by the ML job (citibike_ml/scripts) as <catalog>.ml.trip_features.
with
    trips as (
        select
            s.ride_id,
            s.trip_start_date,
            s.started_at,
            s.start_station_name,
            s.end_station_name,
            s.trip_duration_mins,
            b.rideable_type,
            b.member_casual,
            cast(b.start_lat as double) as start_lat,
            cast(b.start_lng as double) as start_lng,
            cast(b.end_lat as double) as end_lat,
            cast(b.end_lng as double) as end_lng
        from {{ source("silver", "jc_citibike") }} as s
        inner join {{ source("bronze", "jc_citibike") }} as b on s.ride_id = b.ride_id
    )

select
    ride_id,
    trip_start_date,
    start_station_name,
    end_station_name,
    rideable_type,
    member_casual,
    hour(started_at) as start_hour,
    dayofweek(started_at) as start_day_of_week,
    case when dayofweek(started_at) in (1, 7) then 1 else 0 end as is_weekend,
    {{ haversine_km("start_lat", "start_lng", "end_lat", "end_lng") }} as distance_km,
    trip_duration_mins
from trips
where
    start_station_name is not null
    and end_station_name is not null
    and start_lat is not null
    and end_lat is not null
    and trip_duration_mins > 0
    and trip_duration_mins <= 180  -- drop bikes that were never docked properly
