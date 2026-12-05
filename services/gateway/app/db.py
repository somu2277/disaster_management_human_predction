"""SQLAlchemy 2.x SQLite persistence for gateway analysis results."""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import Boolean, Float, Integer, String, Text, create_engine, desc, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from disaster_shared import AnalyzeResponse, DamageCounts, GpsInfo, PriorityInfo, ResultSummary


class Base(DeclarativeBase):
    pass


class AnalysisRecord(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    gps_source: Mapped[str] = mapped_column(String(16), nullable=False, default="none")
    building_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    no_damage_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    minor_damage_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    major_damage_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    destroyed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    worst_class: Mapped[str | None] = mapped_column(String(32), nullable=True)
    survivor_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    priority_score: Mapped[int] = mapped_column(Integer, nullable=False, default=0, index=True)
    priority_level: Mapped[str] = mapped_column(String(16), nullable=False, default="LOW")
    priority_explanation: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    full_json: Mapped[str] = mapped_column(Text, nullable=False)
    original_path: Mapped[str] = mapped_column(String(512), nullable=False)
    annotated_path: Mapped[str] = mapped_column(String(512), nullable=False)
    mock_mode: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


def create_db_engine(database_url: str):
    if database_url.startswith("sqlite:///"):
        db_path = Path(database_url.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    engine = create_engine(database_url, connect_args=connect_args, future=True)
    Base.metadata.create_all(engine)
    return engine


def build_session_factory(database_url: str) -> sessionmaker[Session]:
    engine = create_db_engine(database_url)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def save_analysis(
    session: Session,
    response: AnalyzeResponse,
    original_path: Path,
    annotated_path: Path,
) -> None:
    counts = response.damage.counts or DamageCounts()
    record = AnalysisRecord(
        id=response.id,
        filename=response.filename,
        created_at=response.created_at,
        lat=response.gps.lat,
        lon=response.gps.lon,
        gps_source=response.gps.source,
        building_count=response.damage.building_count or 0,
        no_damage_count=counts.no_damage,
        minor_damage_count=counts.minor_damage,
        major_damage_count=counts.major_damage,
        destroyed_count=counts.destroyed,
        worst_class=response.damage.worst_class,
        survivor_count=response.survivors.count or 0,
        priority_score=response.priority.score,
        priority_level=response.priority.level,
        priority_explanation=response.priority.explanation,
        full_json=json.dumps(response.model_dump(exclude_none=True)),
        original_path=str(original_path),
        annotated_path=str(annotated_path),
        mock_mode=response.mock_mode,
    )
    session.add(record)
    session.commit()


def to_summary(record: AnalysisRecord) -> ResultSummary:
    return ResultSummary(
        id=record.id,
        filename=record.filename,
        created_at=record.created_at,
        gps=GpsInfo(
            lat=record.lat,
            lon=record.lon,
            source=record.gps_source,  # type: ignore[arg-type]
        ),
        building_count=record.building_count,
        damage_counts=DamageCounts(
            no_damage=record.no_damage_count,
            minor_damage=record.minor_damage_count,
            major_damage=record.major_damage_count,
            destroyed=record.destroyed_count,
        ),
        worst_class=record.worst_class,  # type: ignore[arg-type]
        survivor_count=record.survivor_count,
        priority=PriorityInfo(
            score=record.priority_score,
            level=record.priority_level,  # type: ignore[arg-type]
            explanation=record.priority_explanation,
        ),
        mock_mode=record.mock_mode,
    )


def list_results(
    session: Session,
    limit: int = 50,
    offset: int = 0,
) -> tuple[int, list[ResultSummary]]:
    all_rows = session.scalars(
        select(AnalysisRecord).order_by(
            desc(AnalysisRecord.priority_score),
            desc(AnalysisRecord.created_at),
        )
    ).all()
    total = len(all_rows)
    sliced = all_rows[offset : offset + limit]
    return total, [to_summary(r) for r in sliced]


def get_record(session: Session, result_id: str) -> AnalysisRecord | None:
    return session.get(AnalysisRecord, result_id)
