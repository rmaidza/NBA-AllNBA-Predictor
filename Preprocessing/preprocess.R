library(dplyr)

data <- read.csv("nbastats25.csv")

# View missing values
cat("Missing values per column:\n")
print(colSums(is.na(data)))

#set all null values to zero
data[ , names(data) != "Awards"] <- lapply(data[ , names(data) != "Awards"], function(x) {
  data[is.na(data)] <- 0
  return(data)
})


player_counts <- table(data$Player)

multi_team_players <- names(player_counts[player_counts > 1])

data_clean <- data[!(data$Player %in% multi_team_players) | 
                     (data$Player %in% multi_team_players & data$Team %in% c("2TM", "3TM","4TM")), ]


nrow(data_clean)


colnames(data_clean)
# Columns to normalize
columns_to_normalize <- c("G", "GS", "MP", "FG", "FGA", "X3P", "X3PA", "X2P", "X2PA", 
                          "FT", "FTA", "ORB", "DRB","TRB", "TOV", "STL", "AST", "BLK", "PF", "PTS")

#Min-Max normalization
data_clean[columns_to_normalize] <- lapply(data_clean[columns_to_normalize], function(x) {
  (x - min(x)) / (max(x) - min(x))
})


# Add Year column 
data_clean$Year <- 2025

# Binarize Awards
data_clean$All_NBA <- ifelse(grepl("NBA1|NBA2|NBA3", data_clean$Awards), 1, 0)

#One hot encoding player position
data_clean <- data_clean %>%
  mutate(
    position_G = ifelse(Pos %in% c("PG","SG"),1,0),
    position_F = ifelse(Pos %in% c("PF","SF"),1,0),
    position_C = ifelse(Pos == "C",1,0)
  )

names(data_clean)[names(data_clean) == "Awards"]<- "All_NBA"

# Remove "Team","Rank","Position","Awards" and Player.additional columns
data_clean <- data_clean[, !(colnames(data_clean) %in% c("Team", "Rk","Player.additional","Pos","Awards"))]

write.csv(data_clean, "cleannbastats25.csv", row.names = FALSE)

#Please note: I cleaned each NBA Season 1 by 1 before merging into one dataset, this version of the code for example is for the
#2025 data set, there were slight changes ie addition of year column was different for each data set and the read data instruction.


# List of CSV filenames
file_list <- list.files(pattern = "cleannbastats.*\\.csv")

#combine all datasets into one
all_seasons <- do.call(rbind, lapply(file_list, read.csv))

write.csv(all_seasons, "finalnbastats.csv", row.names = FALSE)


