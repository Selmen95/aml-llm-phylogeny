% Numeric references in citation order, preserving title capitalization.
ENTRY { author title journal booktitle year url } {} {}
FUNCTION {article} {}
FUNCTION {inproceedings} {}
READ
FUNCTION {names}
{ author #1 "{f.~}{vv~}{ll}{, jj}" format.name$ write$
  author num.names$ #3 >
    { " \emph{et al.}" write$ }
    { author num.names$ #3 =
        { ", " write$ author #2 "{f.~}{vv~}{ll}{, jj}" format.name$ write$ "," write$ }
        'skip$ if$
      author num.names$ #1 >
        { " and " write$ author author num.names$ "{f.~}{vv~}{ll}{, jj}" format.name$ write$ }
        'skip$ if$
    } if$
}
FUNCTION {reference}
{ "\work{" cite$ * "}" * write$ newline$
  names ", \textquotedblleft{}" write$ title write$ ",\textquotedblright{} " write$
  journal empty$
    { "in \emph{" booktitle * "}, " * year * ". " * write$ }
    { "\emph{" journal * "}, " * year * ", " * write$ }
  if$
  "[Online]. Available: \url{" url * "}" * write$ newline$
}
FUNCTION {start} { "\begin{thebibliography}{9}" write$ newline$ }
FUNCTION {finish} { "\end{thebibliography}" write$ newline$ }
EXECUTE {start}
ITERATE {reference}
EXECUTE {finish}
