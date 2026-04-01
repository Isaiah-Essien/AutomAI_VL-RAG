from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"

    dataset_id: Mapped[str] = mapped_column(String, primary_key=True)
    source_filename: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class DatasetPointer(Base):
    __tablename__ = "dataset_pointer"

    name: Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("datasets.dataset_id", ondelete="CASCADE"),
        nullable=False,
    )


class CaseNote(Base):
    __tablename__ = "case_notes"

    dataset_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("datasets.dataset_id", ondelete="CASCADE"),
        primary_key=True,
    )
    row_id: Mapped[int] = mapped_column(Integer, primary_key=True)

    las_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    casenote_date: Mapped[str] = mapped_column(String, nullable=False)
    casenote_type: Mapped[str] = mapped_column(String, nullable=False)
    casenote_details: Mapped[str] = mapped_column(Text, nullable=False)
    deceased_flag: Mapped[int | None] = mapped_column(Integer, nullable=True)
    considered_disabled: Mapped[int | None] = mapped_column(Integer, nullable=True)
    lives_alone_flag: Mapped[int | None] = mapped_column(Integer, nullable=True)

    created_by_team: Mapped[str | None] = mapped_column(String, nullable=True)
    gender: Mapped[str | None] = mapped_column(String, nullable=True)
    ethnicity: Mapped[str | None] = mapped_column(String, nullable=True)
    religion: Mapped[str | None] = mapped_column(String, nullable=True)
    lsoa_code: Mapped[str | None] = mapped_column(String, nullable=True)
    housing_provider: Mapped[str | None] = mapped_column(String, nullable=True)


class DoNotIgnoreEventAlwaysInclude(Base):
    """
    ORM mirror of ``do_not_ignore_events_always_include_in_summary`` (libsql DDL).

    Runtime access uses ``TursoRepository`` / ``TaxonomyRepository``; this model is optional.
    """

    __tablename__ = "do_not_ignore_events_always_include_in_summary"

    event: Mapped[str] = mapped_column(String, primary_key=True)
    synonyms_keywords_context: Mapped[str] = mapped_column(Text, nullable=False, default="")
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    position: Mapped[int] = mapped_column(Integer, nullable=False, index=True)